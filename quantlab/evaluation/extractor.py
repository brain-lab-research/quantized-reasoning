from __future__ import annotations

from typing import Optional

from quantlab.benchmarks.base import BenchmarkAdapter
from quantlab.core.trace import Trace


def extract_from_trace(trace: Trace, adapter: BenchmarkAdapter) -> Optional[str]:
    """Extract the answer from the full generated text of a trace."""
    rescue = trace.metadata.get("loop_rescue", {})
    if rescue.get("action") in {"commit", "fallback"}:
        return rescue["answer"]
    if rescue.get("action") == "pending_fallback":
        raise ValueError("Cannot score an unfinished FP16 fallback")
    return adapter.extract_answer(trace.generated_text)


def find_first_parseable_answer(trace: Trace, adapter: BenchmarkAdapter) -> tuple[str, int] | None:
    """First token prefix accepted by the task parser, regardless of correctness.

    Uses verified decoded-token boundaries. No reference answer, final prediction,
    substring search or character/token ratio participates in the calculation.
    """
    from quantlab.core.token_data import trace_token_end_offsets

    text = trace.generated_text
    last_end = 0
    for token_position, end in enumerate(trace_token_end_offsets(trace), start=1):
        if end <= last_end:
            continue  # invisible token or incomplete multi-byte character
        last_end = end
        answer = adapter.extract_answer(text[:end])
        if answer is not None and str(answer).strip():
            return answer, token_position
    return None


def find_first_candidate_token_idx(trace: Trace, adapter: BenchmarkAdapter) -> Optional[int]:
    """TTFA: one-based generated-token position of the first parseable answer."""
    candidate = find_first_parseable_answer(trace, adapter)
    return None if candidate is None else candidate[1]


def find_think_close_position(text: str, close_tag: str = "</think>") -> Optional[int]:
    """Return the character offset of the close tag, or None."""
    idx = text.find(close_tag)
    return idx if idx != -1 else None
