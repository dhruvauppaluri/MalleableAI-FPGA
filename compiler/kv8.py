"""8-bit key and value cache (ADR-0019). Integer only; rtl/attention/kv8_unit.sv matches it bit for bit.

Every cache channel has a fixed shift e: a Q16 word x is kept as round(x / 2^e), limited to 127.
Shifts come from calibration, one per layer, key/value head and channel, separately for keys and values.
"""
from math import isqrt

import numpy as np

MAX_SHIFT = 24
QUERY_BITS = 16                                    # magnitude of an aligned query component
WEIGHT_ONE = 1 << 16                               # the largest weight
# exp(-i / 256) = COARSE[i >> 6] * FINE[i & 63], 16 fractional bits; zero from i = 4096.
COARSE = np.rint(np.exp(-np.arange(64) / 4) * WEIGHT_ONE).astype(np.int64)
FINE = np.rint(np.exp(-np.arange(64) / 256) * WEIGHT_ONE).astype(np.int64)


def score_factor(head_dim):
    """round(2^20 / sqrt(head_dim)) without floating point."""
    return (isqrt((1 << 42) // head_dim) + 1) >> 1


def pack(words, shifts):
    """Q16 words to signed bytes, half away from zero, saturating at 127."""
    words, shifts = np.asarray(words, dtype=np.int64), np.asarray(shifts, dtype=np.int64)
    if shifts.min() < 0 or shifts.max() > MAX_SHIFT:
        raise ValueError('cache shift outside range')
    size = np.minimum((np.abs(words) + ((1 << shifts) >> 1)) >> shifts, 127)
    return np.where(words < 0, -size, size).astype(np.int8)


def align(query, shifts):
    """Query times 2^shifts, brought to QUERY_BITS bits, and the right shift that took."""
    query, shifts = np.asarray(query, dtype=np.int64), np.asarray(shifts, dtype=np.int64)
    wide = query << shifts
    length = int(np.bitwise_or.reduce(wide ^ (wide >> 63))).bit_length()
    drop = max(0, length - QUERY_BITS)
    return (wide + ((1 << drop) >> 1)) >> drop, drop


def weigh(scores, drop, head_dim):
    """Weights of raw scores relative to the largest one."""
    index = ((scores.max() - scores) * score_factor(head_dim)) >> (44 - drop)
    kept = index < 4096
    index = np.where(kept, index, 0)
    return np.where(kept, (COARSE[index >> 6] * FINE[index & 63] + (1 << 15)) >> 16, 0)


def attend(query, keys, values, key_shifts, value_shifts):
    """One query over packed keys and values (positions x head_dim), as Q16 words."""
    aligned, drop = align(query, key_shifts)
    weights = weigh(np.asarray(keys, dtype=np.int64) @ aligned, drop, len(aligned))
    total = int(weights.sum())
    sums = weights @ np.asarray(values, dtype=np.int64)
    top = total.bit_length() - 1                   # at least 16: the largest weight is 2^16
    inverse = (1 << (top + 16)) // total
    down = 32 - np.asarray(value_shifts, dtype=np.int64)
    return ((sums >> (top - 16)) * inverse + ((1 << down) >> 1)) >> down
