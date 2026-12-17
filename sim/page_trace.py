"""Generate randomized transactions against the independent paging oracle."""
from random import Random
from sim.sequence_pages import SequencePages


def trace(window):
    rng = Random(323 + window)
    oracle = SequencePages(256, 8, window or None)
    length = {}
    for key in range(2):
        oracle.open(key)
        length[key] = 0
        yield 0, key, window, 0, 0
    for epoch in range(300):
        key = rng.choice(list(length))
        if not window and length[key] > 119:
            oracle.close(key)
            oracle.open(key)
            length[key] = 0
            yield 1, key, 0, 0, 0
            yield 0, key, window, 0, 0
        count = rng.randrange(1, 9)
        for _ in range(count):
            token = rng.getrandbits(32)
            oracle.append(key, token.to_bytes(4, 'little'))
            yield 2, key, token, 0, 0
        history = oracle.read(key)
        yield 5, key, length[key] + count - 1, 0, int.from_bytes(history[-1], 'little')
        if rng.randrange(4):
            oracle.commit(key)
            length[key] += count
            yield 3, key, 0, 0, 0
        else:
            oracle.rollback(key)
            yield 4, key, 0, 0, 0
        if epoch % 19 == 0:
            if 2 in length:
                oracle.close(2)
                del length[2]
                yield 1, 2, 0, 0, 0
            src = rng.randrange(2)
            oracle.copy(src, 2)
            length[2] = length[src]
            yield 6, src, 2, 0, 0
        if epoch % 7 == 0:
            oracle.spill(key)
            yield 7, key, 0, 0, 0
            yield 5, key, 0, 1, 0
            oracle.restore(key)
            yield 7, key, 1, 0, 0
        for sid, size in length.items():
            history = oracle.read(sid)
            if history:
                yield 8, sid, size-len(history), 0, 0
                for i in (0, rng.randrange(len(history)), len(history)-1):
                    yield 5, sid, size-len(history)+i, 0, int.from_bytes(history[i], 'little')
            yield 5, sid, size, 1, 0
            if size > len(history):
                yield 5, sid, size-len(history)-1, 1, 0
    for key in length:
        yield 1, key, 0, 0, 0


if __name__ == '__main__':
    for size in (0, 1, 17, 120):
        for command in trace(size):
            print('%d %d %08x %d %08x' % command)
