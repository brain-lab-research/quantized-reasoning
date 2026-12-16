from __future__ import annotations

import secrets
import sys
from types import SimpleNamespace

import pytest

from quantlab.actors.backends.vllm_backend import VLLMBackend
from quantlab.benchmarks.aime26 import AIME26Adapter
from quantlab.benchmarks.base import BenchmarkExample
from quantlab.benchmarks.gsm8k import GSM8KAdapter
from quantlab.benchmarks.winogrande import WinoGrandeAdapter
from quantlab.core.repetition import TokenLoopMonitor
from quantlab.core.trace import Trace, TraceSegment
from quantlab.core.types import GenerationParams, TimingInfo
from quantlab.evaluation.extractor import extract_from_trace
from quantlab.evaluation.judge import judge
from quantlab.loop_rescue_runner import prepare_loop_rescue_configs
from quantlab.pipeline.loop_rescue import LoopRescueExecutor


def test_paper_answer_parsers_and_priority():
    aime = AIME26Adapter()
    assert aime.extract_answer("Calculations: 3. Final answer: 0277.") == "277"
    assert aime.extract_answer(r"\boxed{277}; 12 trials") == "277"
    for text in (r"\boxed{1000}", r"\boxed{-1}", r"\boxed{1.5}", r"\boxed{27abc}"):
        assert aime.extract_answer(text) is None
    gsm = GSM8KAdapter()
    assert gsm.extract_answer(r"#### 10, then \boxed{42}, then 999") == "42"
    assert gsm.extract_answer(r"\boxed{10} then \boxed{42}") == "42"
    assert gsm.extract_answer("We used 3 values. Final answer: -1,234.5.") == "-1234.5"
    assert gsm.extract_answer("No answer.") is None
    assert gsm.extract_answer(r"\boxed{}") is None
    wino = WinoGrandeAdapter()
    assert wino.extract_answer("Option 1 is wrong. The final answer is 2.") == "2"
    assert wino.extract_answer("Option 2 is wrong. The final answer is 1.") == "1"
    assert wino.extract_answer("12") is None


class CharTokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text)),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class FakeEngine:
    def __init__(self, text, batch_size=1, fail=False):
        self.text, self.batch_size, self.fail = text, batch_size, fail
        self.position, self.aborted, self.active = 0, [], False

    def has_unfinished_requests(self):
        return self.active

    def add_request(self, request_id, prompt, sampling):
        self.external_id = request_id
        self.request_id = request_id + "-assigned"
        self.prompt, self.sampling, self.active = prompt, sampling, True
        return self.request_id

    def step(self):
        if self.fail:
            raise RuntimeError("engine failure")
        self.position = min(len(self.text), self.position + self.batch_size)
        text = self.text[:self.position]
        finished = self.position == len(self.text)
        if finished:
            self.active = False
        return [SimpleNamespace(request_id=self.external_id, finished=finished,
                                outputs=[SimpleNamespace(text=text, token_ids=list(map(ord, text)))])]

    def abort_request(self, ids):
        self.aborted.extend(ids)
        self.active = False


def backend_with_engine(monkeypatch, engine):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(**kw)))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(CUMULATIVE="cumulative")))
    backend = VLLMBackend("example/model")
    backend._llm = SimpleNamespace(llm_engine=engine, get_tokenizer=CharTokenizer)
    return backend


def test_online_backend_aborts_at_trigger_instead_of_generating_tail(monkeypatch):
    engine = FakeEngine("7xyzxyzxyzTHIS_MUST_NOT_BE_GENERATED")
    backend = backend_with_engine(monkeypatch, engine)
    result = backend.generate_until_loop("question", GenerationParams(),
                                        TokenLoopMonitor(3, 3, 32), AIME26Adapter().extract_answer)
    assert result[0] == "7xyzxyzxyz"
    assert engine.position == 10
    assert engine.aborted == [engine.external_id]
    assert result.token_metadata["loop_stop"] == {
        "detected_at_token": 10, "observed_extra_tokens": 0,
        "pre_loop_candidate": {"answer": "7", "token_position": 1},
    }
    assert result[2].total_ms > 0


def test_engine_output_burst_cannot_supply_a_post_trigger_commit_answer(monkeypatch):
    # Prefix before the trigger has no digits; the first answer is in overshoot.
    engine = FakeEngine("ababab42TAIL", batch_size=8)
    backend = backend_with_engine(monkeypatch, engine)
    result = backend.generate_until_loop("question", GenerationParams(),
                                        TokenLoopMonitor(2, 3, 32), AIME26Adapter().extract_answer)
    assert result[1] == 8  # include all actually emitted tokens in the cost
    assert result.token_metadata["loop_stop"] == {
        "detected_at_token": 6, "observed_extra_tokens": 2, "pre_loop_candidate": None,
    }
    assert engine.aborted


def test_natural_completion_and_error_cleanup(monkeypatch):
    engine = FakeEngine("unique")
    backend = backend_with_engine(monkeypatch, engine)
    result = backend.generate_until_loop("question", GenerationParams(),
                                        TokenLoopMonitor(), AIME26Adapter().extract_answer)
    assert result[0] == "unique"
    assert "loop_stop" not in result.token_metadata
    assert engine.aborted == []
    engine = FakeEngine("unique", fail=True)
    backend = backend_with_engine(monkeypatch, engine)
    with pytest.raises(RuntimeError, match="engine failure"):
        backend.generate_until_loop("question", GenerationParams(),
                                    TokenLoopMonitor(), AIME26Adapter().extract_answer)
    assert engine.aborted == [engine.external_id]


class Actor:
    def __init__(self, text, stop=None):
        self.text, self.stop, self.calls = text, stop, []

    def generate(self, trace, **kwargs):
        self.calls.append((trace.prompt, trace.generated_text, kwargs))
        metadata = {"token_ids": list(map(ord, self.text)),
                    "token_end_offsets": list(range(1, len(self.text) + 1))}
        if self.stop is not None:
            metadata["loop_stop"] = self.stop
        return TraceSegment("actor", self.text, len(self.text), trace.next_token_idx,
                             timing=TimingInfo(total_ms=10), metadata=metadata), None


def test_commit_returns_first_candidate_even_when_incorrect():
    lowbit = Actor(r"\boxed{7}, later \boxed{42}, repeating", {
        "detected_at_token": 20, "pre_loop_candidate": {"answer": "7", "token_position": 9}})
    fp = Actor(r"\boxed{42}")
    adapter = AIME26Adapter()
    executor = LoopRescueExecutor(lowbit, fp, adapter)
    trace = executor.run_lowbit("test", "question")
    assert trace.metadata["loop_rescue"]["action"] == "commit"
    assert fp.calls == []
    example = BenchmarkExample("test", "question", "42")
    assert judge(trace, example, adapter).predicted == "7"
    assert judge(trace, example, adapter).is_correct is False


def test_fallback_restarts_original_question_with_full_budget_and_counts_failed_work():
    lowbit = Actor("repeating", {"detected_at_token": 9, "pre_loop_candidate": None})
    fp = Actor(r"\boxed{42}")
    adapter = AIME26Adapter()
    executor = LoopRescueExecutor(lowbit, fp, adapter, fallback_kwargs={"max_new_tokens": 32768})
    trace = executor.run_lowbit("test", "original question")
    with pytest.raises(ValueError, match="unfinished"):
        extract_from_trace(trace, adapter)
    trace = executor.run_fallback(trace)
    assert fp.calls[0][:2] == ("original question", "")
    assert fp.calls[0][2]["max_new_tokens"] == 32768
    assert trace.total_generated_tokens == len(lowbit.text) + len(fp.text)
    assert trace.segments[1].start_token_idx == len(lowbit.text)
    assert extract_from_trace(trace, adapter) == "42"
    assert sum(s.timing.total_ms for s in trace.segments) == 20


def test_invalid_fp16_answer_does_not_leak_a_lowbit_post_trigger_answer():
    lowbit = Actor(r"loop then \boxed{42}", {"detected_at_token": 4, "pre_loop_candidate": None})
    fp = Actor("invalid")
    adapter = AIME26Adapter()
    executor = LoopRescueExecutor(lowbit, fp, adapter)
    trace = executor.run_fallback(executor.run_lowbit("test", "question"))
    assert adapter.extract_answer(trace.generated_text) == "42"
    assert extract_from_trace(trace, adapter) is None


def test_non_looping_trace_does_not_use_fallback():
    lowbit, fp = Actor(r"\boxed{42}"), Actor("unused")
    trace = LoopRescueExecutor(lowbit, fp, AIME26Adapter()).run_lowbit("test", "question")
    assert trace.metadata["loop_rescue"]["action"] == "none"
    assert fp.calls == []


def test_cli_validates_fp16_and_resolves_full_budgets(tmp_path):
    import runpy
    from pathlib import Path
    import yaml
    from click.testing import CliRunner

    root = Path(__file__).resolve().parents[1]
    low_path = root / "configs/math500/qwen32b_gptq2bit/single_gptq2bit.yaml"
    fp_path = root / "configs/math500/qwen32b_fp16/single_fp16.yaml"
    low, fp = yaml.safe_load(low_path.read_text()), yaml.safe_load(fp_path.read_text())
    seed = secrets.randbits(31)
    configs = prepare_loop_rescue_configs(low, fp, seed=seed)
    assert all(c.pipeline[0].max_new_tokens == 32768 for c in configs)
    with pytest.raises(ValueError, match="unquantized FP16"):
        prepare_loop_rescue_configs(low, low, seed=seed)
    from copy import deepcopy
    wrong_fp = deepcopy(fp)
    wrong_fp["actors"][0]["backend_kwargs"]["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="dtype override"):
        prepare_loop_rescue_configs(low, wrong_fp, seed=seed)
    wrong_fp["actors"][0]["backend_kwargs"] = {"quantization": "gptq"}
    with pytest.raises(ValueError, match="quantization override"):
        prepare_loop_rescue_configs(low, wrong_fp, seed=seed)
    main = runpy.run_path(str(root / "scripts/run_loop_rescue.py"))["main"]
    output = tmp_path / "policy.yaml"
    result = CliRunner().invoke(main, [str(low_path), str(fp_path), "--seed", str(seed),
                                      "--write-config", str(output)])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(output.read_text())["execution_policy"] == "online_loop_rescue"


def test_full_runner_saves_commits_fallback_scores_and_both_attempt_costs(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    import yaml
    from quantlab.artifacts.store import ArtifactStore
    from quantlab.benchmarks.math500 import MATH500Adapter
    from quantlab.loop_rescue_runner import run_loop_rescue

    root = Path(__file__).resolve().parents[1]
    low, fp = prepare_loop_rescue_configs(
        yaml.safe_load((root / "configs/math500/qwen32b_gptq2bit/single_gptq2bit.yaml").read_text()),
        yaml.safe_load((root / "configs/math500/qwen32b_fp16/single_fp16.yaml").read_text()),
        seed=secrets.randbits(31),
    )
    low.output.base_dir = str(tmp_path)
    examples = [BenchmarkExample(key, "question " + key, "42")
                for key in ("commit", "fallback", "normal")]
    adapter = MATH500Adapter()
    monkeypatch.setattr(adapter, "load", lambda **kwargs: examples)
    monkeypatch.setattr("quantlab.loop_rescue_runner.BenchmarkRegistry.build", lambda name: adapter)

    class RunActor(Actor):
        def __init__(self, lowbit):
            super().__init__("")
            self.lowbit, self.loaded, self.unloads = lowbit, False, 0

        def generate(self, trace, **kwargs):
            self.loaded = True
            self.text, self.stop = r"\boxed{42}", None
            if self.lowbit and trace.example_id == "commit":
                self.text = r"\boxed{7} loop"
                self.stop = {"detected_at_token": len(self.text),
                             "pre_loop_candidate": {"answer": "7", "token_position": 4}}
            elif self.lowbit and trace.example_id == "fallback":
                self.text = "loop"
                self.stop = {"detected_at_token": len(self.text), "pre_loop_candidate": None}
            return super().generate(trace, **kwargs)

        def is_loaded(self):
            return self.loaded

        def unload(self):
            self.loaded = False
            self.unloads += 1

    low_actor, fp_actor = RunActor(True), RunActor(False)
    monkeypatch.setattr("quantlab.loop_rescue_runner.ActorRegistry.build",
                        lambda cfg: low_actor if cfg.quantization.value == "gptq" else fp_actor)
    run_id = run_loop_rescue(low, fp)
    store = ArtifactStore(str(tmp_path))
    judgements = {row["example_id"]: row for row in store.load_judgements(run_id)}
    assert judgements["commit"]["predicted"] == "7"
    assert judgements["commit"]["is_correct"] is False
    assert judgements["fallback"]["is_correct"] is True
    assert len(fp_actor.calls) == 1
    assert fp_actor.calls[0][:2] == ("question fallback", "")
    assert low_actor.unloads == fp_actor.unloads == 1
    traces = {trace.example_id: trace for trace in store.load_traces(run_id)}
    assert len(traces["fallback"].segments) == 2
    summary = json.loads((tmp_path / run_id / "summary.json").read_text())
    assert summary["accuracy"] == 2 / 3
    assert summary["fallback_examples"] == 1
    assert summary["run_wall_ms"] > 0
    assert (tmp_path / run_id / "provenance.json").exists()
