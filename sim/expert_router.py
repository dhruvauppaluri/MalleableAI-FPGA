"""Host oracle for proposed ADR-0016. No product opcode is allocated."""
from operator import index


def _word(value):
    value = index(value)
    if not -(1 << 31) <= value < (1 << 31):
        raise OverflowError('Q16 word')
    return value


def route(logits, k, exponential):
    scores = list(map(_word, logits))
    k = index(k)
    if not 1 <= k <= len(scores) or len(exponential) != 4097:
        raise ValueError('router geometry')
    ids = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    peak = scores[ids[0]]
    selected = []
    for i in ids:
        pos = min(4096, (peak - scores[i] + 128) // 256)
        weight = index(exponential[pos])
        if not 0 <= weight <= 1 << 30 or (not pos and weight != 1 << 30):
            raise ValueError('invalid exponential')
        selected.append((i, weight))
    return selected


def mix(logits, k, exponential, experts):
    selected = route(logits, k, exponential)
    rows = [tuple(map(_word, experts[i])) for i, _ in selected]
    if not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('expert width')
    denom = sum(weight for _, weight in selected)
    output = []
    for column in zip(*rows, strict=True):
        total = sum(x * w for x, (_, w) in zip(column, selected, strict=True))
        magnitude = (abs(total) + denom // 2) // denom
        output.append(_word(-magnitude if total < 0 else magnitude))
    return output
