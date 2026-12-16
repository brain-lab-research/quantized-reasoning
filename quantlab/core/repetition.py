"""Paper loop detector: >=4 identical token 20-grams in a rolling 1024-token window."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LoopEvent:
    # One-based token position: the final token of the occurrence triggering detection.
    detected_at: int
    ngram: tuple[int, ...]
    count: int


class TokenLoopMonitor:
    """Incremental counterpart of the offline detector, one generated token at a time."""

    def __init__(self, ngram_size: int = 20, max_repeats: int = 4,
                 window_size: int = 1024) -> None:
        if ngram_size < 1 or max_repeats < 1 or window_size < ngram_size:
            raise ValueError("Require ngram_size >= 1, max_repeats >= 1, window_size >= ngram_size")
        self.ngram_size = ngram_size
        self.max_repeats = max_repeats
        self.window_size = window_size
        self._tail: deque[int] = deque(maxlen=ngram_size)
        self._counts: Counter[tuple[int, ...]] = Counter()
        self._active: deque[tuple[int, tuple[int, ...]]] = deque()
        self.position = 0
        self.event: LoopEvent | None = None

    def push(self, token_id: int) -> LoopEvent | None:
        if self.event is not None:
            return self.event
        self.position += 1
        self._tail.append(token_id)
        if len(self._tail) < self.ngram_size:
            return None
        left = max(0, self.position - self.window_size)
        while self._active and self._active[0][0] < left:
            _start, old = self._active.popleft()
            self._counts[old] -= 1
            if not self._counts[old]:
                del self._counts[old]
        gram = tuple(self._tail)
        self._active.append((self.position - self.ngram_size, gram))
        self._counts[gram] += 1
        if self._counts[gram] >= self.max_repeats:
            self.event = LoopEvent(self.position, gram, self._counts[gram])
        return self.event


def first_token_loop(
    token_ids: Sequence[int], ngram_size: int = 20,
    max_repeats: int = 4, window_size: int = 1024,
) -> LoopEvent | None:
    """Earliest detection; overlapping n-grams must fit wholly inside the window."""
    monitor = TokenLoopMonitor(ngram_size, max_repeats, window_size)
    for token_id in token_ids:
        event = monitor.push(token_id)
        if event is not None:
            return event
    return None
