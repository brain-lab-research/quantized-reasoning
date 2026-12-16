from __future__ import annotations

import secrets

import pytest

from quantlab.config.paper import apply_paper_profile
from quantlab.config.schema import ExperimentConfig
from quantlab.core.repetition import first_token_loop
from quantlab.core.token_data import (
    TokenizedResult, generation_token_metadata, trace_token_end_offsets, trace_token_ids,
)
from quantlab.core.trace import Trace, TraceSegment
from quantlab.evaluation.judge import JudgementResult
from quantlab.metrics.generation import CommitGapMetric, LoopDetectedMetric, LoopOnsetTokensMetric
from quantlab.metrics.registry import MetricRegistry
from quantlab.switching.triggers import LoopDetector


def trace_with_ids(ids):
    segment = TraceSegment("lowbit", "x" * len(ids), len(ids), 0,
                           metadata={"token_ids": ids, "token_end_offsets": list(range(1, len(ids) + 1))})
    return Trace("test", "", [segment])


def judgement(correct=True, predicted="42"):
    return JudgementResult("test", predicted, "42", correct, predicted is not None)


def test_default_token_detector_four_occurrences_and_earliest_detection():
    ids = list(range(20)) * 4 + list(range(100, 1500))
    trace = trace_with_ids(ids)
    assert first_token_loop(ids[:79]) is None
    assert first_token_loop(ids).detected_at == 80
    trigger = LoopDetector().evaluate(trace, trace.segments[-1])
    assert trigger.should_switch
    assert trigger.metadata["detected_at_token"] == 80
    assert LoopDetectedMetric().compute(trace, judgement()) == 1
    assert LoopOnsetTokensMetric().compute(trace, judgement()) == 80


def test_window_counts_only_ngrams_wholly_inside_and_allows_overlaps():
    assert first_token_loop([1, 2, 3] * 4, 3, 4, 12).detected_at == 12
    assert first_token_loop([1, 2, 3] * 4, 3, 4, 11) is None
    assert first_token_loop([9] * 23).detected_at == 23  # four overlapping 20-grams


def test_global_repeats_outside_window_are_not_a_loop():
    ids = []
    for i in range(4):
        ids.extend(range(20))
        ids.extend(range(10000 * (i + 1), 10000 * (i + 1) + 1024))
    assert first_token_loop(ids) is None


def test_rolling_counts_match_naive_prefix_reference():
    from collections import Counter

    for salt in range(100):
        ids = [(i * i + salt * i + salt) % 4 for i in range(70)]
        expected = None
        for end in range(1, len(ids) + 1):
            window = ids[max(0, end - 15):end]
            counts = Counter(tuple(window[i:i + 2]) for i in range(len(window) - 1))
            if counts and max(counts.values()) >= 3:
                expected = end
                break
        event = first_token_loop(ids, 2, 3, 15)
        assert (event.detected_at if event else None) == expected


@pytest.mark.parametrize("args", [(0, 4, 1024), (20, 0, 1024), (20, 4, 19)])
def test_invalid_detector_parameters(args):
    with pytest.raises(ValueError):
        first_token_loop([], *args)


def answer_trace():
    # Nonuniform token lengths ensure no character-ratio estimate can pass.
    pieces = ["working ", "\\boxed", "{", "7", "}", " then ", "\\boxed{42}", " tail"]
    ends, total = [], 0
    for piece in pieces:
        total += len(piece)
        ends.append(total)
    return Trace("test", "", [TraceSegment("lowbit", "".join(pieces), len(pieces), 0,
                 metadata={"token_ids": list(range(len(pieces))), "token_end_offsets": ends})],
                 metadata={"benchmark": "aime26"})


@pytest.mark.parametrize("correct,predicted", [(True, "42"), (False, "42"), (False, None)])
def test_ttfa_first_wrong_candidate_without_correctness_or_final_prediction_filter(correct, predicted):
    trace = answer_trace()
    metric = MetricRegistry.build("tokens_to_first_answer")
    assert metric.compute(trace, judgement(correct, predicted)) == 4
    assert CommitGapMetric().compute(trace, judgement(correct, predicted)) == 4 / 8


def test_ttfa_no_parseable_answer_and_no_fabricated_positions():
    trace = trace_with_ids([1, 2, 3])
    trace.metadata["benchmark"] = "aime26"
    assert MetricRegistry.build("tokens_to_first_answer").compute(trace, judgement()) == -1
    assert CommitGapMetric().compute(trace, judgement()) == -1
    trace.segments[0].metadata.pop("token_end_offsets")
    with pytest.raises(ValueError, match="verified"):
        MetricRegistry.build("tokens_to_first_answer").compute(trace, judgement())
    trace.segments[0].metadata.pop("token_ids")
    with pytest.raises(ValueError, match="token_ids"):
        LoopDetectedMetric().compute(trace, judgement())


def test_token_metadata_roundtrip_and_aligned_split():
    trace = Trace.from_dict(answer_trace().to_dict())
    original_ids = trace_token_ids(trace)
    original_ends = trace_token_end_offsets(trace)
    left, right = trace.segments[0].split_at(original_ends[4])
    split = Trace("test", "", [left, right])
    assert left.token_count == 5
    assert trace_token_ids(split) == original_ids
    assert trace_token_end_offsets(split) == original_ends
    bad_left, _ = trace.segments[0].split_at(1)
    assert "token_ids" not in bad_left.metadata  # split inside the first token


def test_verified_offsets_include_hidden_eos_and_unicode_completion():
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": [11, 12], "offset_mapping": [(0, 1), (1, 2)]}

        def decode(self, ids, **kwargs):
            return "" if ids == [99] or not ids else "ab"

    metadata = generation_token_metadata(Tokenizer(), [11, 12, 99], "ab")
    assert metadata["token_end_offsets"] == [1, 2, 2]
    assert "token_end_offsets" not in generation_token_metadata(Tokenizer(), [0, 0], "ab")
    result = TokenizedResult(("ab", 3, None), metadata)
    text, count, timing = result
    assert (text, count, timing) == ("ab", 3, None)
    assert result.token_metadata == metadata

    class ByteTokenizer(Tokenizer):
        def __call__(self, text, **kwargs):
            return {"input_ids": [11, 12], "offset_mapping": [(0, 1), (0, 1)]}

    assert generation_token_metadata(ByteTokenizer(), [11, 12], "é")["token_end_offsets"] == [0, 1]


def test_paper_profile_resolves_all_seeds_decoding_and_actual_runner_budget():
    seed = secrets.randbits(31)
    raw = {"experiment_name": "test", "benchmark": {"name": "math500"},
           "max_total_tokens": 32768,
           "actors": [{"actor_id": "lowbit", "model_id": "example/checkpoint",
                       "backend": "vllm", "quantization": "gptq",
                       "quantization_config": {"bits": 2},
                       "backend_kwargs": {},
                       "generation_params": {}}],
           "pipeline": [{"actor_id": "lowbit", "max_new_tokens": 30720}]}
    resolved = apply_paper_profile(raw, seed=seed)
    cfg = ExperimentConfig.model_validate(resolved)
    assert "seed" not in raw["benchmark"]  # no mutation of the exploratory preset
    assert cfg.pipeline_max_total_tokens == cfg.pipeline[0].max_new_tokens == 32768
    params = cfg.actors[0].generation_params
    assert (params.temperature, params.top_p, params.top_k, params.seed) == (0.6, 0.95, 20, seed)
    assert cfg.benchmark.seed == cfg.actors[0].backend_kwargs["seed"] == seed
    assert cfg.actors[0].quantization_config == {"bits": 2}
    assert "tokens_to_first_correct" not in [m.name for m in cfg.metrics]
    for budget in (4096, 8192):
        assert apply_paper_profile(raw, seed=seed, budget=budget)["pipeline_max_total_tokens"] == budget
    raw["pipeline"].append({"actor_id": "lowbit"})
    with pytest.raises(ValueError, match="single-stage"):
        apply_paper_profile(raw, seed=seed)


def test_paper_cli_writes_resolved_config_and_rejects_ignored_seed(tmp_path):
    import runpy
    from pathlib import Path
    import yaml
    from click.testing import CliRunner

    root = Path(__file__).resolve().parents[1]
    main = runpy.run_path(str(root / "scripts/run_experiment.py"))["main"]
    preset = str(root / "configs/math500/qwen32b_gptq2bit/single_gptq2bit.yaml")
    output = str(tmp_path / "resolved.yaml")
    seed = secrets.randbits(31)
    result = CliRunner().invoke(main, [preset, "--paper-profile", "--seed", str(seed), "--write-config", output])
    assert result.exit_code == 0, result.output
    cfg = yaml.safe_load(Path(output).read_text())
    assert cfg["pipeline_max_total_tokens"] == 32768
    assert cfg["actors"][0]["generation_params"]["seed"] == seed
    result = CliRunner().invoke(main, [preset, "--seed", str(seed), "--write-config", output])
    assert result.exit_code != 0
    assert "require --paper-profile" in result.output
    result = CliRunner().invoke(main, [preset, "--paper-profile", "--write-config", output])
    assert result.exit_code != 0
    assert "requires an explicit --seed" in result.output


def test_absent_ttfa_is_excluded_from_all_aggregate_paths(tmp_path):
    from quantlab.artifacts.aggregator import ResultAggregator
    from quantlab.artifacts.run_summary import aggregate_metrics_mean
    from quantlab.artifacts.store import ArtifactStore
    from quantlab.runner import _build_run_summary

    rows = [{"example_id": "parsed_wrong", "tokens_to_first_answer": 5, "commit_gap": 0.5},
            {"example_id": "no_answer", "tokens_to_first_answer": -1, "commit_gap": -1},
            {"example_id": "no_alignment", "tokens_to_first_answer": None, "commit_gap": None}]
    assert aggregate_metrics_mean(rows) == {"tokens_to_first_answer": 5.0, "commit_gap": 0.5}
    cfg = ExperimentConfig(experiment_name="test", benchmark={"name": "aime26"},
                           actors=[], pipeline=[])
    summary = _build_run_summary(run_id="test", config=cfg, n_examples=3, judgements=[],
                                metrics_rows=rows, error_count=0, output_dir=str(tmp_path))
    assert summary["tokens_to_first_answer_mean"] == 5
    assert summary["tokens_to_first_answer_n"] == 1
    store = ArtifactStore(str(tmp_path))
    run_id = store.new_run("test", cfg.model_dump())
    for row in rows:
        store.save_metrics(run_id, row["example_id"], {k: v for k, v in row.items() if k != "example_id"})
    comparison = ResultAggregator(store).compare_runs([run_id], ["tokens_to_first_answer"])
    assert comparison.iloc[0]["tokens_to_first_answer_mean"] == 5
    assert (tmp_path / run_id / "provenance.json").exists()
