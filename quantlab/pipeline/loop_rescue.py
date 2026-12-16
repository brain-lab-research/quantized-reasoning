"""Online low-bit stopping, pre-loop commitment, and fresh FP16 reruns."""
from __future__ import annotations

import time

from quantlab.core.repetition import TokenLoopMonitor
from quantlab.core.trace import Trace


class LoopRescueExecutor:
    """Two waves allow one GPU to run low-bit requests, then pending FP16 reruns.

    Failed low-bit work remains in the trace and token/timing totals. Fallback
    scoring uses only the fresh FP16 output; no low-bit prefix is passed to it.
    """

    def __init__(self, lowbit_actor, fallback_actor, adapter, *,
                 lowbit_kwargs=None, fallback_kwargs=None,
                 ngram_size=20, max_repeats=4, window_size=1024):
        self.lowbit_actor = lowbit_actor
        self.fallback_actor = fallback_actor
        self.adapter = adapter
        self.lowbit_kwargs = lowbit_kwargs or {}
        self.fallback_kwargs = fallback_kwargs or {}
        self.detector_kwargs = dict(ngram_size=ngram_size, max_repeats=max_repeats,
                                    window_size=window_size)

    def run_lowbit(self, example_id: str, prompt: str) -> Trace:
        trace = Trace(example_id, prompt, metadata={"benchmark": self.adapter.name})
        segment, _ = self.lowbit_actor.generate(
            trace, loop_monitor=TokenLoopMonitor(**self.detector_kwargs),
            answer_parser=self.adapter.extract_answer, **self.lowbit_kwargs,
        )
        trace.append_segment(segment)
        stop = segment.metadata.get("loop_stop")
        if stop is None:
            trace.metadata["loop_rescue"] = {"action": "none"}
            trace.finished_at = time.time()
            return trace
        candidate = stop.get("pre_loop_candidate")
        if candidate is not None and candidate["token_position"] < stop["detected_at_token"]:
            trace.metadata["loop_rescue"] = {"action": "commit", **candidate,
                                             "detected_at_token": stop["detected_at_token"]}
            trace.finished_at = time.time()
        else:
            trace.metadata["loop_rescue"] = {"action": "pending_fallback",
                                             "detected_at_token": stop["detected_at_token"]}
        return trace

    def run_fallback(self, trace: Trace) -> Trace:
        if trace.metadata.get("loop_rescue", {}).get("action") != "pending_fallback":
            raise ValueError("FP16 rerun requires a pending loop fallback")
        # Restart from the original question, not the failed reasoning context.
        fresh = Trace(trace.example_id, trace.prompt)
        segment, _ = self.fallback_actor.generate(fresh, **self.fallback_kwargs)
        segment.start_token_idx = trace.total_generated_tokens
        trace.append_segment(segment)
        trace.metadata["loop_rescue"].update(
            action="fallback", answer=self.adapter.extract_answer(segment.text),
        )
        trace.finished_at = time.time()
        return trace
