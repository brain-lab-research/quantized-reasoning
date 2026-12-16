"""Run the paper's direct W2A16 +L intervention on one GPU in two waves."""
from __future__ import annotations

import time

from quantlab.actors.registry import ActorRegistry
from quantlab.artifacts.store import ArtifactStore
from quantlab.benchmarks.registry import BenchmarkRegistry
from quantlab.config.paper import apply_paper_profile
from quantlab.config.schema import ExperimentConfig
from quantlab.core.types import HandoffMode, SegmentRole, StagePromptPlacement
from quantlab.metrics.registry import MetricRegistry
from quantlab.pipeline.loop_rescue import LoopRescueExecutor
from quantlab.runner import _build_actor_config, _build_run_summary, _record_example


def prepare_loop_rescue_configs(lowbit_raw, fallback_raw, *, seed, budget=32768):
    lowbit = ExperimentConfig.model_validate(apply_paper_profile(lowbit_raw, seed=seed, budget=budget))
    fallback = ExperimentConfig.model_validate(apply_paper_profile(fallback_raw, seed=seed, budget=budget))
    actor = lowbit.actors[0]
    if actor.quantization != "gptq" or actor.quantization_config.get("bits") != 2:
        raise ValueError("The paper +L runner requires a W2A16 GPTQ actor")
    if actor.precision != "fp16":
        raise ValueError("W2A16 requires FP16 activations")
    fp = fallback.actors[0]
    if fp.precision != "fp16" or fp.quantization != "none":
        raise ValueError("Fallback must be unquantized FP16")
    for model in (actor, fp):
        if model.backend_kwargs.get("dtype") not in (None, "", "float16", "half"):
            raise ValueError("Backend dtype override must preserve FP16 activations")
        allowed_quantization = (None, "", "gptq") if model is actor else (None, "")
        if model.backend_kwargs.get("quantization") not in allowed_quantization:
            raise ValueError("Backend quantization override contradicts the paper actor")
    if actor.generation_params != fp.generation_params:
        raise ValueError("Low-bit and FP16 decoding settings must match")
    if lowbit.benchmark.name != fallback.benchmark.name:
        raise ValueError("Low-bit and FP16 configs must use the same benchmark")
    for name in ("handoff_mode", "stage_prompt", "stage_prompt_placement", "stage_system_prompt",
                 "stop_sequences"):
        if getattr(lowbit.pipeline[0], name) != getattr(fallback.pipeline[0], name):
            raise ValueError(f"Low-bit and FP16 prompt settings differ: {name}")
    if lowbit.pipeline[0].handoff_mode != "full_prefill":
        raise ValueError("Direct loop rescue requires full_prefill")
    if fp.actor_id == actor.actor_id:
        fp.actor_id += "_fallback"
        fallback.pipeline[0].actor_id = fp.actor_id
    return lowbit, fallback


def _generation_kwargs(config):
    stage = config.pipeline[0]
    return dict(max_new_tokens=stage.max_new_tokens,
                stop_sequences=stage.stop_sequences or None,
                role=SegmentRole(stage.role), handoff_mode=HandoffMode(stage.handoff_mode),
                prompt_suffix=stage.stage_prompt, handoff_plan_label=stage.handoff_plan_label,
                stage_prompt_placement=StagePromptPlacement(stage.stage_prompt_placement),
                stage_system_prompt=stage.stage_system_prompt)


def run_loop_rescue(lowbit: ExperimentConfig, fallback: ExperimentConfig, *, verbose=False):
    """Stop low-bit loops online, then rerun pending examples from the original prompt.

    Model loading and waiting between waves are not per-example generation time.
    Whole-run wall time is saved separately; no historical speedup is asserted.
    """
    started = time.perf_counter()
    store = ArtifactStore(lowbit.output.base_dir)
    run_id = store.new_run(lowbit.experiment_name + "_loop_rescue", {
        "experiment_name": lowbit.experiment_name + "_loop_rescue",
        "execution_policy": "online_loop_rescue",
        "benchmark": lowbit.benchmark.model_dump(),
        "actors": [a.model_dump() for a in (lowbit.actors[0], fallback.actors[0])],
        "lowbit_config": lowbit.model_dump(), "fallback_config": fallback.model_dump(),
    })
    print(f"Loop-rescue run: {store.run_dir(run_id)}", flush=True)
    adapter = BenchmarkRegistry.build(lowbit.benchmark.name)
    examples = adapter.load(**lowbit.benchmark.model_dump(exclude={"name"}))
    low_actor = ActorRegistry.build(_build_actor_config(lowbit.actors[0]))
    fp_actor = ActorRegistry.build(_build_actor_config(fallback.actors[0]))
    executor = LoopRescueExecutor(low_actor, fp_actor, adapter,
                                  lowbit_kwargs=_generation_kwargs(lowbit),
                                  fallback_kwargs=_generation_kwargs(fallback))
    metrics = [MetricRegistry.build(m.name, **m.kwargs) for m in lowbit.metrics]

    def save(example, trace):
        _record_example(store=store, run_id=run_id, config=lowbit, metrics=metrics,
                        adapter=adapter, example=example, trace=trace, verbose=verbose)

    pending = []
    try:
        for example in examples:
            trace = executor.run_lowbit(example.example_id, example.prompt)
            if trace.metadata["loop_rescue"]["action"] == "pending_fallback":
                pending.append((example, trace))
            else:
                save(example, trace)
    finally:
        if low_actor.is_loaded():
            low_actor.unload()
    try:
        for example, trace in pending:
            save(example, executor.run_fallback(trace))
    finally:
        if fp_actor.is_loaded():
            fp_actor.unload()
    summary = _build_run_summary(run_id=run_id, config=lowbit, n_examples=len(examples),
                                 judgements=store.load_judgements(run_id),
                                 metrics_rows=store.load_metrics(run_id), error_count=0,
                                 output_dir=str(store.run_dir(run_id)))
    summary.update(execution_policy="online_loop_rescue", fallback_examples=len(pending),
                   run_wall_ms=(time.perf_counter() - started) * 1000)
    store.save_summary(run_id, summary)
    return run_id
