"""Bit-accurate integer references for V2 vector, attention, scale, and DMA overlap."""


def clamp_i8(value):
    if value > 127:
        return 127
    if value < -128:
        return -128
    return int(value)


def isqrt(n):
    n = int(n)
    if n <= 0:
        return 0
    bit = 1 << 30
    while bit > n:
        bit >>= 2
    root = 0
    while bit:
        trial = root + bit
        if n >= trial:
            n -= trial
            root = (root >> 1) + bit
        else:
            root >>= 1
        bit >>= 2
    return root


def residual(a, b):
    return [clamp_i8(int(x) + int(y)) for x, y in zip(a, b)]


def rmsnorm(xs, gain=256):
    n = len(xs)
    sumsq = sum(int(x) * int(x) for x in xs)
    mean_sq = sumsq // n
    rms = isqrt(mean_sq)
    if rms == 0:
        rms = 1
    return [clamp_i8((int(x) * int(gain)) // rms) for x in xs]


def rope_pair(x0, x1, cos_q15, sin_q15):
    y0 = (int(x0) * int(cos_q15) - int(x1) * int(sin_q15)) >> 15
    y1 = (int(x1) * int(cos_q15) + int(x0) * int(sin_q15)) >> 15
    return clamp_i8(y0), clamp_i8(y1)


def exp_weight(delta):
    if delta <= 0:
        return 256
    if delta >= 16:
        return 0
    return 256 >> ((int(delta) + 1) // 2)


def streaming_attention(q, keys, values, causal=None):
    """Integer online softmax with a shift LUT. Not IEEE-754 softmax."""
    m = -2**30
    sumw = 0
    acc = [0] * len(q)
    for i, (k, v) in enumerate(zip(keys, values)):
        if causal is not None and not causal[i]:
            continue
        score = sum(int(a) * int(b) for a, b in zip(q, k))
        if score > m:
            decay = exp_weight(score - m)
            acc = [a * decay // 256 for a in acc]
            sumw = sumw * decay // 256
            m = score
            weight = 256
        else:
            weight = exp_weight(m - score)
        sumw += weight
        acc = [a + weight * int(b) for a, b in zip(acc, v)]
    if sumw == 0:
        return [0] * len(q)
    return [clamp_i8(a // sumw) for a in acc]


def block_scaled_dot(partials, scales, shift=8):
    """Apply per-block scale before the reduction, not one shift at the end."""
    total = 0
    for partial, scale in zip(partials, scales):
        total += (int(partial) * int(scale)) >> shift
    return total


def dma_overlap(tiles, fill_lat, compute_lat, depth=2):
    """Cycle-accurate double-buffer fill/compute. Returns stall/overlap counts."""
    filled = computed = 0
    fill_rem = compute_rem = 0
    fill_busy = compute_busy = False
    fill_cycles = compute_cycles = stall = overlap = 0
    cycles = 0
    while computed < tiles:
        cycles += 1
        can_fill = (not fill_busy) and filled < tiles and (filled - computed) < depth
        can_compute = (not compute_busy) and computed < filled
        want_compute = computed < tiles
        if want_compute and not can_compute and not compute_busy:
            stall += 1
        if can_fill:
            fill_busy = True
            fill_rem = fill_lat
        if can_compute:
            compute_busy = True
            compute_rem = compute_lat
        doing_fill = fill_busy
        doing_compute = compute_busy
        if doing_fill:
            fill_cycles += 1
            fill_rem -= 1
            if fill_rem == 0:
                fill_busy = False
                filled += 1
        if doing_compute:
            compute_cycles += 1
            compute_rem -= 1
            if compute_rem == 0:
                compute_busy = False
                computed += 1
        if doing_fill and doing_compute:
            overlap += 1
        if cycles > 1_000_000:
            raise RuntimeError('dma overlap model diverged')
    return {
        'cycles': cycles,
        'fill_cycles': fill_cycles,
        'compute_cycles': compute_cycles,
        'stall_cycles': stall,
        'overlap_cycles': overlap,
        'overlap_percent': overlap / max(1, cycles),
    }
