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


def int4_unpack(packed):
    lo = int(packed) & 0xF
    hi = (int(packed) >> 4) & 0xF
    if lo >= 8:
        lo -= 16
    if hi >= 8:
        hi -= 16
    return lo, hi


def block_scaled_dot(partials, scales, shift=8):
    """Apply per-block scale before the reduction, not one shift at the end."""
    total = 0
    for partial, scale in zip(partials, scales):
        total += (int(partial) * int(scale)) >> shift
    return total


SIGMOID_Q8_BINS = (6, 9, 15, 24, 37, 56, 81, 111, 143, 173, 198, 218, 231, 240, 246, 250)


def sigmoid_q8(x):
    idx = (int(x) + 128) >> 4
    if idx < 0:
        idx = 0
    if idx > 15:
        idx = 15
    return SIGMOID_Q8_BINS[idx]


def silu_i8(x):
    return clamp_i8((int(x) * sigmoid_q8(x)) >> 8)


def swiglu_i8(gate, up):
    return clamp_i8((silu_i8(gate) * int(up)) >> 8)


def round_ties_away(value, shift):
    """Numeric contract 0.2: divide by 2^shift, halfway magnitudes away from zero."""
    value = int(value)
    shift = int(shift)
    if shift <= 0:
        return value
    denom = 1 << shift
    sign = 1 if value >= 0 else -1
    mag = abs(value)
    q, r = divmod(mag, denom)
    half = denom >> 1
    if r > half or r == half:
        q += 1
    return sign * q


def requant_params(weight_rows):
    """Per-tensor shift so worst-case |W|·|x| with |x|<=127 maps into INT8."""
    peak = 0
    for row in weight_rows:
        s = 0
        for v in row:
            s += abs(int(v))
        if s > peak:
            peak = s
    peak *= 127
    if peak <= 127:
        return 1, 0
    shift = 0
    while (peak >> shift) > 127:
        shift += 1
        if shift > 62:
            break
    return 1, shift


def matvec_i8(weight_rows, x, multiplier=1, shift=0):
    """INT8×INT8 → INT32 accumulate → contract 0.2 requant to INT8."""
    try:
        import numpy as np
        accs = np.asarray(weight_rows, dtype=np.int32) @ np.asarray(list(x), dtype=np.int32)
        return [clamp_i8(round_ties_away(int(a) * int(multiplier), shift)) for a in accs]
    except ImportError:
        out = []
        for row in weight_rows:
            acc = 0
            for a, b in zip(row, x):
                acc += int(a) * int(b)
            out.append(clamp_i8(round_ties_away(acc * int(multiplier), shift)))
        return out


def logits_i32(weight_rows, x):
    """LM head: INT32 dots, no requant (argmax on the accumulator)."""
    try:
        import numpy as np
        accs = np.asarray(weight_rows, dtype=np.int32) @ np.asarray(list(x), dtype=np.int32)
        return [int(a) for a in accs]
    except ImportError:
        return [sum(int(a) * int(b) for a, b in zip(row, x)) for row in weight_rows]


def rmsnorm_gains(xs, gains):
    n = len(xs)
    sumsq = sum(int(x) * int(x) for x in xs)
    rms = isqrt(sumsq // n) or 1
    return [clamp_i8((int(x) * int(g)) // rms) for x, g in zip(xs, gains)]


def apply_rope(vec, position, theta=1000000.0, rotary_dim=None):
    import math
    n = len(vec)
    rd = n if rotary_dim is None else min(int(rotary_dim), n)
    rd -= rd % 2
    out = [int(v) for v in vec]
    for i in range(0, rd, 2):
        freq = 1.0 / (float(theta) ** (i / max(1, rd)))
        angle = int(position) * freq
        cos_q15 = int(round(math.cos(angle) * 32767.0))
        sin_q15 = int(round(math.sin(angle) * 32767.0))
        out[i], out[i + 1] = rope_pair(out[i], out[i + 1], cos_q15, sin_q15)
    return out


def float_softmax_attention(q, keys, values, causal=None, score_div=1.0):
    """IEEE-style softmax on the same int8 q/k/v. Host reference only."""
    import math
    scores = []
    denom = float(score_div) if score_div else 1.0
    for i, key in enumerate(keys):
        if causal is not None and not causal[i]:
            scores.append(None)
            continue
        scores.append(sum(float(a) * float(b) for a, b in zip(q, key)) / denom)
    finite = [s for s in scores if s is not None]
    peak = max(finite) if finite else 0.0
    weights = []
    for score in scores:
        if score is None:
            weights.append(0.0)
        else:
            weights.append(math.exp(score - peak))
    total = sum(weights) or 1.0
    weights = [w / total for w in weights]
    acc = [0.0] * len(q)
    for weight, value in zip(weights, values):
        acc = [a + weight * float(b) for a, b in zip(acc, value)]
    return {
        'y_float': acc,
        'y': [clamp_i8(int(round(x))) for x in acc],
        'weights': weights,
    }


def lut_softmax_gap(q, keys, values, causal=None):
    """Integer shift-LUT vs float softmax. Reports the gap; does not hide it.

    `raw` compares LUT(dots) to exp(dots). Unscaled int8 dots are huge, so both
    collapse toward argmax. `scaled` uses score/sqrt(dim) on the float side and
    dots>>6 on a copy of the LUT path so the LUT's 16-count window is visible.
    """
    import math
    lut = streaming_attention(q, keys, values, causal)
    raw = float_softmax_attention(q, keys, values, causal, score_div=1.0)
    scaled_float = float_softmax_attention(
        q, keys, values, causal, score_div=math.sqrt(max(1, len(q)))
    )

    def _shifted_lut():
        m = -2**30
        sumw = 0
        acc = [0] * len(q)
        for i, (k, v) in enumerate(zip(keys, values)):
            if causal is not None and not causal[i]:
                continue
            score = sum(int(a) * int(b) for a, b in zip(q, k)) >> 6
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

    shifted = _shifted_lut()
    abs_raw = [abs(int(a) - int(b)) for a, b in zip(lut, raw['y'])]
    abs_scaled = [abs(int(a) - int(b)) for a, b in zip(shifted, scaled_float['y'])]
    return {
        'lut': lut,
        'float_raw_rounded': raw['y'],
        'float_scaled_rounded': scaled_float['y'],
        'lut_score_shift6': shifted,
        'mean_abs_i8_raw': sum(abs_raw) / max(1, len(abs_raw)),
        'max_abs_i8_raw': max(abs_raw) if abs_raw else 0,
        'mean_abs_i8_scaled': sum(abs_scaled) / max(1, len(abs_scaled)),
        'max_abs_i8_scaled': max(abs_scaled) if abs_scaled else 0,
        'exact_i8_match_raw': lut == raw['y'],
        'exact_i8_match_scaled': shifted == scaled_float['y'],
        'dim': len(q),
        'seq': len(keys),
    }


def dma_overlap_closed(tiles, fill_lat, compute_lat, depth=2):
    """O(1) ping-pong latency. Use this for long frozen tapes; cycle-accurate
    dma_overlap is for small self-checks (it counts per-cycle handshake)."""
    tiles = max(1, int(tiles))
    fill_lat = max(1, int(fill_lat))
    compute_lat = max(1, int(compute_lat))
    if depth <= 1:
        cycles = tiles * (fill_lat + compute_lat)
        overlap = 0
    else:
        cycles = fill_lat + (tiles - 1) * max(fill_lat, compute_lat) + compute_lat
        overlap = (tiles - 1) * min(fill_lat, compute_lat)
    return {
        'cycles': cycles,
        'fill_cycles': tiles * fill_lat,
        'compute_cycles': tiles * compute_lat,
        'stall_cycles': max(0, cycles - tiles * compute_lat),
        'overlap_cycles': overlap,
        'overlap_percent': overlap / max(1, cycles),
    }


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
