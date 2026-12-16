"""Generated token IDs and verified text offsets; never estimate from word counts."""
from __future__ import annotations

from quantlab.core.trace import Trace


class TokenizedResult(tuple):
    """Keep the backend tuple API while carrying generation tokens to the actor."""

    def __new__(cls, values: tuple, metadata: dict):
        obj = super().__new__(cls, values)
        obj.token_metadata = metadata
        return obj


def generation_token_metadata(tokenizer, token_ids, text: str) -> dict:
    ids = list(token_ids)
    metadata = {"token_ids": ids}
    # Offset mappings are accepted only if re-encoding reproduces the actual
    # generated IDs. Trailing hidden EOS/stop tokens may have no visible text.
    # Non-round-trippable output still has IDs for loop detection, but must not
    # acquire a fabricated TTFA position.
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        encoded_ids = list(encoded["input_ids"])
        if encoded_ids == ids[:len(encoded_ids)] and len(encoded_ids) <= len(ids):
            tail = tokenizer.decode(ids[len(encoded_ids):], skip_special_tokens=True)
            if not tail:
                spans = encoded["offset_mapping"]
                # Byte pieces can share one Unicode character span. That
                # character becomes visible only after its last token piece.
                ends = [min(end, spans[i + 1][0]) if i + 1 < len(spans) else end
                        for i, (_start, end) in enumerate(spans)]
                metadata["token_end_offsets"] = ends + [len(text)] * (len(ids) - len(ends))
    except (TypeError, ValueError, NotImplementedError, AttributeError, KeyError):
        pass
    if "token_end_offsets" not in metadata:
        metadata["token_alignment_error"] = "Generated IDs do not have verified text offsets"
    return metadata


def trace_token_ids(trace: Trace) -> list[int]:
    ids: list[int] = []
    for segment in trace.segments:
        tokens = segment.metadata.get("token_ids")
        if tokens is None or len(tokens) != segment.token_count:
            raise ValueError("Token metrics require saved generated token_ids for every segment")
        ids.extend(tokens)
    return ids


def trace_token_end_offsets(trace: Trace) -> list[int]:
    """Text character end offset after each generated token, including hidden EOS."""
    ends: list[int] = []
    char_base = 0
    for segment in trace.segments:
        offsets = segment.metadata.get("token_end_offsets")
        if (offsets is None or len(offsets) != segment.token_count
                or offsets != sorted(offsets)
                or any(end < 0 or end > len(segment.text) for end in offsets)):
            raise ValueError("TTFA requires verified token_end_offsets; no proportional estimate is used")
        ends.extend(char_base + end for end in offsets)
        char_base += len(segment.text)
    return ends
