"""Another word list for a compiled guesser (ADR-0023, ADR-0027): only the changed rows are rewritten, between requests.

A place of the list is a row of each guesser's `words` matrix and a record of the guess table. Commands name places,
never words, so they stay the same. `relist` gives the exact reference of the new list and `patch` the bytes to write; the
patched image equals a fresh compile (tests/test_guesser_list.py).
"""
import copy
from dataclasses import replace

import numpy as np

from .scaled_integer import scaled_rows

BEAT, GROUP, BLOCK = 1024, 256, 128 * 1024         # wide streams (ADR-0018): 256 scales, then their 256 rows, in whole beats
ORDER = [4 * (c % 8) + c // 8 for c in range(32)]


def follow(ranked, wanted):
    """The deployed list with the words of `wanted` that it lacks in the places of its rarest words."""
    size, out, need = len(ranked), list(ranked), list(dict.fromkeys(wanted))
    have, keep = set(out), set(need)
    new = [w for w in need if w not in have][:size // 2]
    free = [i for i in range(size - 1, -1, -1) if out[i] not in keep][:len(new)]
    for i, w in zip(free, new):
        out[i] = w
    return out


class ListRows:
    """The rows of any word. embedding: the checkpoint's; outs: (first, second guesser's `out`), as in training."""

    def __init__(self, embedding, spread, outs):
        self.embedding, self.spread, self.outs = embedding, spread, [np.asarray(out, dtype=np.float64) for out in outs]
        self.ready = None

    @classmethod
    def load(cls, path, checkpoint):
        """From the ROWS.npz of guesser_export and the checkpoint's embedding."""
        from optimizer.serving.guesser_export import embedding_of
        data = np.load(path)
        return cls(embedding_of(checkpoint), float(data['spread']), [data['first'], data['second']])

    def __call__(self, ids):
        """(bytes, scales) of the words `ids` for each guesser."""
        ids = np.asarray(ids)
        if self.ready:
            return [(rows[ids], scales[ids]) for rows, scales in self.ready]
        vectors = np.asarray(self.embedding[ids], dtype=np.float64) / self.spread
        return [scaled_rows((vectors @ out).astype(np.float32)) for out in self.outs]

    def prepare(self):
        """Work out the rows of every word once: 2 KB a word, after which a new list takes no arithmetic."""
        parts = [self(np.arange(a, min(a + 8192, len(self.embedding)))) for a in range(0, len(self.embedding), 8192)]
        self.ready = [tuple(np.concatenate(x) for x in zip(*(part[k] for part in parts))) for k in range(len(self.outs))]
        return self


def relist(guesser, words, rows):
    """The exact reference with the list `words`, which has the length of its own. `rows` is a ListRows."""
    words = [int(w) for w in words]
    if len(words) != len(guesser.words) or len(set(words)) != len(words) or min(words) < 0:
        raise ValueError('invalid word list')
    changed = [i for i, (a, b) in enumerate(zip(guesser.words, words)) if a != b]
    new = copy.copy(guesser)
    new.words, new.matrices, new.trace, new.projection_trace = words, dict(guesser.matrices), {}, {}
    if changed:
        for name, (part, scales) in zip(('words', 'ahead.words'), rows([words[i] for i in changed])):
            matrix, steps = (x.copy() for x in guesser.matrices[name])
            matrix[changed], steps[changed] = part, scales
            new.matrices[name] = matrix, steps
    return new


def patch(program, words, rows):
    """(program with the list `words`, writes) for a program of three lanes compiled with another list of the same length:
    writes are (byte address, bytes). The program's memory is not changed: see `apply`."""
    live, memory = program.live, memoryview(program.memory).cast('B')
    words = tuple(int(w) for w in words)
    if not getattr(live, 'lists', ()) or len(live.words) != len(words) or len(set(words)) != len(words) or min(words) < 0:
        raise ValueError('expected a program of three lanes and a list of the same length')
    changed = np.flatnonzero(np.array(live.words) != np.array(words))
    if not len(changed):
        return program, []
    new, writes = np.array(words)[changed], []
    group, row = changed // GROUP, changed % GROUP
    for base, (part, scales) in zip(live.lists, rows(new)):
        deep = -(-part.shape[1] // BEAT)                                       # beats of a row
        start = base + group * (GROUP * deep + 1) * BEAT
        places = np.concatenate(((start + (1 + row * deep) * BEAT)[:, None] + np.arange(deep) * BEAT, start[:, None]), axis=None)   # the beats touched: rows, then scales
        padded = np.zeros((len(part), deep * BEAT), dtype=np.uint8)
        padded[:, :part.shape[1]] = part.view(np.uint8)
        blocks = np.unique(places // BLOCK)
        stored = np.stack([np.frombuffer(memory[b * BLOCK:(b + 1) * BLOCK], dtype=np.uint8) for b in blocks]).reshape(len(blocks), 32, BLOCK // BEAT, 32)
        whole = np.empty_like(stored)
        whole[:, ORDER] = stored
        whole = whole.transpose(0, 2, 1, 3).reshape(-1, BEAT).copy()            # beats in logical order
        beat = np.searchsorted(blocks, places // BLOCK) * (BLOCK // BEAT) + places % BLOCK // BEAT
        whole[beat[:-len(changed)]] = padded.reshape(-1, BEAT)
        whole.view('<u4')[beat[-len(changed):], row] = scales.astype('<u4')
        whole = whole.reshape(len(blocks), BLOCK // BEAT, 32, 32).transpose(0, 2, 1, 3)[:, ORDER]
        writes.append((blocks, whole))
    if len(np.intersect1d(writes[0][0], writes[1][0])):                         # other matrices of the guesser lie between them
        raise ValueError('the word matrices share a block')
    writes = [(int(b) * BLOCK, data.tobytes()) for blocks, whole in writes for b, data in zip(blocks, whole)]
    size = 4 * live.record_words
    table = 4 * live.spare - size * len(words)
    records = np.frombuffer(memory, dtype=np.uint8, count=size * (int(new.max()) + 1), offset=4 * live.records).reshape(-1, size)
    breaks = np.flatnonzero(np.diff(changed) != 1) + 1                          # neighbours go in one write
    for places, ids in zip(np.split(changed, breaks), np.split(new, breaks)):
        writes.append((table + int(places[0]) * size, records[ids].tobytes()))
    return replace(program, live=replace(live, words=words)), writes


def apply(memory, writes):
    """The writes, in an image held as a bytearray."""
    for address, data in writes:
        memory[address:address + len(data)] = data
