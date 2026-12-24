"""Synthetic ADR-0015 convolution and gated DeltaNet arithmetic oracles."""
import json
from operator import index
import numpy as np
from compiler.scaled_integer import divide_round, integer_array, q16_array, Q

ONE = 1 << 30


def conv3(history, token, taps):
    history, token, taps = map(q16_array, (history, token, taps))
    if token.ndim != 1 or history.shape != (2, token.size) or taps.shape != (3, token.size):
        raise ValueError('expected two preceding tokens and three channelwise taps')
    inputs = np.vstack((history, token))
    total = (inputs.astype(object) * taps).sum(axis=0)
    return q16_array(divide_round(total, ONE)), inputs[1:].copy()


def checked_slot(state, fraction):
    slot = integer_array(state)
    if fraction == 16:
        return q16_array(slot)
    if fraction != 30:
        raise ValueError('invalid state format')
    if any(not -(1 << 63) <= int(x) < 1 << 63 for x in slot.flat):
        raise OverflowError('state exceeds signed 64 bits')
    return slot.astype(np.int64)


def recurrent(state, q, k, v, decay, beta, fraction):
    decay, beta = index(decay), index(beta)
    if not (0 <= decay <= ONE and 0 <= beta <= ONE):
        raise ValueError('invalid gates')
    q, k, v = map(q16_array, (q, k, v))
    state = checked_slot(state, fraction)
    if (q.ndim != 1 or k.shape != q.shape or v.ndim != 1 or
            state.shape != (k.size, v.size)):
        raise ValueError('invalid recurrent shape')
    decayed = checked_slot(divide_round(state.astype(object) * decay, ONE), fraction)
    prediction = divide_round(k.astype(object) @ decayed, Q)
    error = v.astype(object) * (1 << (fraction - 16)) - prediction
    correction = divide_round(error * beta, ONE)
    change = divide_round(np.outer(k.astype(object), correction), Q)
    updated = checked_slot(decayed.astype(object) + change, fraction)
    output = divide_round(q.astype(object) @ updated, 1 << fraction)
    return q16_array(output), updated


def pilot(steps=1024):
    rng = np.random.default_rng(1516)
    def floats(shape):
        return rng.normal(0, .2, shape).astype(np.float32)
    def fixed(x, scale=Q):
        return np.rint(x.astype(np.float64) * scale).astype(np.int64)
    x = floats((steps+2, 16))
    taps = floats((3, 16))
    states = {f: np.zeros((16, 16), dtype=np.int64) for f in (16, 30)}
    reference = np.zeros((16, 16), dtype=np.float32)
    history = fixed(x[:2])
    errors = {'conv': [], 'Q16': [], 'Q30': []}
    for t in range(steps):
        output, history = conv3(history, fixed(x[t+2]), fixed(taps, ONE))
        errors['conv'].append(output / Q - (x[t:t+3]*taps).sum(axis=0))
        q, k, v = floats((3, 16))
        k /= np.linalg.norm(k)
        q /= np.linalg.norm(q) * 4
        decay, beta = np.float32(rng.uniform(.97, 1)), np.float32(rng.uniform())
        reference *= decay
        reference += np.outer(k, (v - k @ reference) * beta)
        for f in states:
            out, states[f] = recurrent(states[f], fixed(q), fixed(k), fixed(v),
                                       round(float(decay)*ONE), round(float(beta)*ONE), f)
            errors['Q'+str(f)].append(out / Q - q @ reference)
    return dict(seed=1516, steps=steps, size=16, synthetic=True,
                errors={k: dict(max_abs=float(np.max(np.abs(v))),
                                rms=float(np.sqrt(np.mean(np.square(v))))) for k,v in errors.items()})


if __name__ == '__main__':
    print(json.dumps(pilot(), indent=2))
