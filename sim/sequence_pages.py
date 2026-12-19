"""ADR-0014 functional oracle, one instance per KV layer.

Tokens are opaque immutable byte strings. Full pages can be shared, while
speculative tails are private. No bus timing or prefetch behavior is modeled.
"""
from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass
class Sequence:
    pages: deque = field(default_factory=deque)
    tail: list = field(default_factory=list)
    pending: list = field(default_factory=list)
    spill: tuple | None = None


class SequencePages:
    def __init__(self, blocks, block_tokens, window=None):
        if min(blocks, block_tokens) < 1 or (window is not None and window < 1):
            raise ValueError('invalid geometry')
        self.free = deque(range(blocks))
        self.size = block_tokens
        self.window = window
        self.refs = Counter()
        self.memory = {}
        self.sequences = {}

    def _resident(self, key):
        seq = self.sequences[key]
        if seq.spill is not None:
            raise ValueError('sequence spilled')
        return seq

    def open(self, key):
        if key in self.sequences:
            raise ValueError('duplicate sequence')
        self.sequences[key] = Sequence()

    def _release(self, page):
        self.refs[page] -= 1
        if not self.refs[page]:
            del self.memory[page], self.refs[page]
            self.free.append(page)

    def close(self, key):
        for page in self.sequences.pop(key).pages:
            self._release(page)

    def copy(self, key, dest):
        seq = self._resident(key)
        if seq.pending:
            raise ValueError('unresolved tail')
        self.open(dest)
        self.sequences[dest] = Sequence(seq.pages.copy(), seq.tail.copy())
        self.refs.update(seq.pages)

    def append(self, key, token):
        seq = self._resident(key)
        if not isinstance(token, bytes) or not token or len(seq.pending) >= 8:
            raise ValueError('invalid token or full speculative tail')
        seq.pending.append(token)

    def rollback(self, key):
        self._resident(key).pending.clear()

    def _store(self, seq, tokens):
        # Retain a partial page locally. Check capacity before mutation.
        count = len(tokens) // self.size
        if count > len(self.free):
            raise BufferError('free FIFO exhausted')
        for start in range(0, count * self.size, self.size):
            page = self.free.popleft()
            self.memory[page] = tuple(tokens[start:start + self.size])
            self.refs[page] = 1
            seq.pages.append(page)
        seq.tail = list(tokens[count * self.size:])

    def commit(self, key):
        seq = self._resident(key)
        tokens = seq.tail + seq.pending
        if self.window is not None:
            tokens = tokens[-self.window:]
            keep = (self.window - len(tokens) + self.size - 1) // self.size
            drop = max(0, len(seq.pages) - keep)
            reclaim = sum(self.refs[p] == 1 for p in list(seq.pages)[:drop])
            if len(tokens) // self.size > len(self.free) + reclaim:
                raise BufferError('free FIFO exhausted')
            for _ in range(drop):
                self._release(seq.pages.popleft())
        self._store(seq, tokens)
        seq.pending.clear()

    def read(self, key):
        seq = self._resident(key)
        tokens = [v for p in seq.pages for v in self.memory[p]] + seq.tail + seq.pending
        return tuple(tokens if self.window is None else tokens[-self.window:])

    def spill(self, key):
        seq = self._resident(key)
        if seq.pending:
            raise ValueError('unresolved tail')
        seq.spill = self.read(key)
        while seq.pages:
            self._release(seq.pages.popleft())
        seq.tail.clear()

    def restore(self, key):
        seq = self.sequences[key]
        if seq.spill is None:
            raise ValueError('resident sequence')
        self._store(seq, seq.spill)
        seq.spill = None
