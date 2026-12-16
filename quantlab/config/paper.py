"""Explicit paper settings for direct single-stage evaluation configs."""
from __future__ import annotations

from copy import deepcopy


def apply_paper_profile(raw: dict, *, seed: int, budget: int = 32768) -> dict:
    """Resolve H.3 defaults without relabelling exploratory configs as paper runs.

    Seed affects evaluation/sampling only. This function never quantizes weights.
    Historical replicate settings and quantization runs are not inferred.
    """
    if budget not in (4096, 8192, 32768):
        raise ValueError("Paper budgets are 4096, 8192 and 32768 generated tokens")
    cfg = deepcopy(raw)
    if len(cfg.get("pipeline", [])) != 1 or len(cfg.get("actors", [])) != 1:
        raise ValueError("The paper profile supports direct single-stage runs only; "
                         "hybrid/plan/rescue recipes need their own verified configs")
    actor = cfg["actors"][0]
    stage = cfg["pipeline"][0]
    if actor.get("backend", "transformers") != "vllm":
        raise ValueError("The paper profile requires the reported vLLM backend")
    if stage.get("exit_conditions"):
        raise ValueError("Direct paper runs must not contain early-exit conditions")
    cfg.pop("max_total_tokens", None)  # Not an ExperimentConfig field.
    cfg["pipeline_max_total_tokens"] = budget
    cfg["benchmark"]["seed"] = seed
    params = actor.setdefault("generation_params", {})
    params.update(max_new_tokens=budget, temperature=0.6, top_p=0.95, top_k=20, seed=seed)
    backend = actor.setdefault("backend_kwargs", {})
    backend["seed"] = seed  # vLLM engine seed as well as SamplingParams seed.
    # Let vLLM derive context capacity from the model. A legacy 32K
    # context override would leave less than 32K for generation after prefill.
    backend.pop("max_model_len", None)
    stage["max_new_tokens"] = budget
    cfg["metrics"] = [{"name": name} for name in (
        "accuracy", "parse_rate", "reasoning_length", "loop_detected", "loop_onset_tokens",
        "think_closed", "tokens_to_first_answer", "commit_gap", "total_generation_ms",
        "tokens_per_second",
    )]
    return cfg
