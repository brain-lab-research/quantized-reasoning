# Paper protocol and code provenance

This document aligns definitions with the supplied camera-ready manuscript,
Appendix H and the method/metrics sections. It does not assert that this patch
or the public HEAD produced historical paper results.

## Code versions

The upstream snapshot used for this review is
`a31d02b7426d9d0cb5d02d6a0e2ef1f28fcb6fdf` from
<https://github.com/brain-lab-research/quantized-reasoning>.
That is a pinned **review baseline**, not a verified paper-run commit.
The historical paper-run code commit, run-to-table mapping, checkpoint revisions
and raw run manifests have not been supplied. They cannot be recovered merely
by changing the current implementation.

New runs write `config.json` (resolved configuration) and `provenance.json`
(actual Git commit/status, source file hashes, package versions, OS, detected GPU
and supplied checkpoint revisions). A null checkpoint revision is explicitly
unpinned. Pin weights/tokenizer revisions before archival reruns. Keep the
resolved configs, provenance, traces and per-example outputs together.

## Reported environment

| Scope | Manuscript settings |
|---|---|
| Main experiments | One NVIDIA A100 80 GB; AMD EPYC 9554; 1.5 TB host RAM |
| Main software | Ubuntu 24.04; CUDA 13.2; Python 3.13; PyTorch 2.11.0; Transformers 4.57.6; vLLM 0.23.0 |
| NVFP4 experiments | NVIDIA B200 |

These are **reported settings**, not an environment independently verified by
this code change. The existing `requirements-vllm-cu130.txt`,
`requirements-vllm-cu124.txt` and `scripts/vllm_env.sh` are other deployment/perf
environments. They must not be presented as the main paper lockfile. No new
tested lockfile is claimed without recreating the reported GPU environment.

## Decoding and run configuration

The explicit `--paper-profile` option for direct single-stage configs sets:

| Setting | Value |
|---|---|
| Generated-token budget | 32768; budget ablations 4096 and 8192 |
| Temperature | 0.6 |
| top-p / top-k | 0.95 / 20 |
| Evaluation/sampling/engine seed | Supplied externally with `--seed`; no fixed value is selected |
| Checkpoint and quantization settings | Taken unchanged from the selected input config |
| Context capacity | Model-native capacity (legacy `max_model_len` override removed) |

Context capacity is separate from the generation budget. The model must support
the entire prompt plus requested generation budget; vLLM validates that limit.
No new historical context setting is inferred. The profile uses the runner's
actual `pipeline_max_total_tokens` field. Exploratory presets sometimes use
`max_total_tokens`, which the existing Pydantic schema ignores; their legacy
30720-token stage caps must not be described as a full 32768-token paper run.
The profile corrects both caps without changing those exploratory presets.

Use `--write-config PATH` to inspect a resolved config without importing GPU
backends or loading a model. Multi-stage/hybrid/plan/rescue recipes are rejected
by this direct-run profile; their budgets and prompts need separate verified
configs rather than silently changing the method.

The seed is a required external argument to the paper profile, shared by
benchmark evaluation, sampling and the vLLM engine. No historical replicate
settings are inferred from exploratory presets. The historical per-run configs,
whether weights were re-quantized, and the checkpoint used for each replicate
remain unverified. The current runner loads existing checkpoints; its seed
changes evaluation ordering and sampling, not quantization/calibration. A sampling
rerun must not be labelled an independent quantization replicate without separate
quantizer configs, calibration data and resulting weight revisions.

## Loop metric and trigger

Both `loop_detected`/`loop_onset_tokens` and `loop_detector` now call the same
token-ID implementation. At each generated-token prefix, they consider its
last 1024 generated tokens. Any identical contiguous 20-token n-gram occurring
at least four times triggers detection. Occurrences may overlap and must fit
entirely in that window. The trace is looping if this happens at any prefix.
`loop_onset_tokens` is the one-based token position of the fourth occurrence's
last token (detection time), not the start of the first occurrence; absent is -1.

The old sentence heuristic remains separately available as
`sentence_loop_detected` / `sentence_loop_onset_tokens`. It is not paper loop
rate. Word counts and global word 5-grams are no longer used by `loop_detector`.

The generic pipeline condition remains a segment-boundary diagnostic. The actual
online +L entry point is `scripts/run_loop_rescue.py`:

```bash
python scripts/run_loop_rescue.py \
    configs/math500/qwen32b_gptq2bit/single_gptq2bit.yaml \
    configs/math500/qwen32b_fp16/single_fp16.yaml \
    --seed "$RUN_SEED" --budget 32768
```

This path uses vLLM V1 `add_request` / `step` / `abort_request`, targeting
[vLLM 0.23](https://docs.vllm.ai/en/v0.23.0/api/vllm/v1/engine/llm_engine/).
It checks newly emitted token IDs incrementally and aborts the active request
when the detector fires. It keeps the first answer accepted by the existing
task parser strictly before the trigger, regardless of correctness. A candidate
found only after the trigger cannot be committed. If an engine output contains
multiple tokens, emitted overshoot is retained in the cost and recorded as
`observed_extra_tokens`; it is never used to find a pre-loop answer.

Commit returns the saved candidate, rather than re-extracting a later answer
from the stopped text. Without a pre-loop candidate, Fallback reruns the original
question in unquantized FP16 with the full generation budget, without passing the
failed low-bit reasoning. Its final answer alone is scored, including parse
failure; the failed low-bit attempt remains in token/time totals.

The single-GPU runner completes the low-bit wave, unloads that model, then runs
queued FP16 fallbacks. Per-example generation time is the sum of both attempts;
low-bit time includes detector/parser/abort work. Model loading and waiting
between waves are excluded from this generation metric. `run_wall_ms` separately
records whole-run wall time, including those costs. These timings must not be
presented as immediate per-request serving latency or as reproduced paper speedups.
This direct +L runner does not silently turn a multi-stage +P recipe into +P+L.

Use `--write-config PATH` to inspect both resolved configs without loading models.
The low-bit config must specify W2A16 GPTQ; the fallback must be unquantized FP16,
with the same benchmark and prompt settings. Generic `run_experiment.py` remains
the entry point for direct runs and existing multi-stage experiments.

## Final answer parsers

AIME uses the last boxed answer, otherwise the final numeric field; only integers
in the target range are accepted. GSM8K also gives the last boxed answer priority
over numeric fallback (including outputs formatted with `####`). WinoGrande
uses the last standalone choice index, rather than the first one mentioned.
These parsers are shared across precision regimes. Parser changes can alter
saved accuracy/trace metrics and require recomputation from original outputs.

## TTFA and commitment gap

`tokens_to_first_answer` is paper TTFA: the first one-based generated-token
position at which the **task's answer extractor** accepts a nonempty answer
from that prefix. It uses neither the reference answer nor final-trace
correctness/prediction. This also handles a first wrong candidate followed by a
later correct answer. The same benchmark extractor is used for final scoring;
its parsing rules therefore determine what is considered parseable. For
example, numeric fallbacks can accept a number earlier than a boxed answer.
Parsing rules should be preserved and versioned across precision regimes.

`commit_gap` is `(generated_tokens - TTFA) / generated_tokens`, as in Section 5.
Both return -1 for no parseable answer. Absent (-1) and unavailable (null)
values are excluded from token-position/gap means; observed counts are reported
by the runner and comparison table. Incorrect but parseable answers remain included. `tokens_to_first_correct` remains a
legacy approximate correct-answer substring diagnostic; it is not TTFA and is
excluded by the paper profile.

Backends save **actual generated token IDs** in segment metadata. Text offsets
are accepted only when tokenizer re-encoding matches those IDs (allowing hidden
trailing stop/EOS tokens). Non-round-trippable output keeps IDs for repetition
but has no verified TTFA alignment. Missing offsets/IDs produce unavailable
metrics (`null` in runner outputs), not a guessed position or a false negative.
Old traces containing only text and a token count are insufficient for exact
recomputation. In particular, changing these definitions does not retroactively
update previously saved metrics or validate the numbers in the paper.

## Verification still needed for a historical paper release

Recover the original code commit and table-to-run mapping; recover the original
replicate configs; supply immutable checkpoint/calibration revisions and
the original environment/run manifests. Recompute affected trace metrics from
token-level outputs, and run GPU integration/online-policy measurements in the
reported environment before claiming a verified reproduction. The new online path
is covered by mocked-engine/runner regression tests; an actual GPU run has not
been performed as part of this patch.
