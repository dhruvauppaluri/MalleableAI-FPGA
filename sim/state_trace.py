"""One value column and one convolution channel with discarded shadow writes."""
import numpy as np
from sim.state_pilot import recurrent, conv3, Q, ONE


def packed(x, bits=32):
    return sum((int(v) % (1 << bits)) << (i * bits) for i, v in enumerate(np.ravel(x)))


rng = np.random.default_rng(152)
states = {f: np.zeros((8, 1), dtype=np.int64) for f in (16, 30)}
history = np.zeros((2, 1), dtype=np.int64)
for step in range(512):
    q, k = rng.integers(-Q//4, Q//4, (2, 8))
    v = rng.integers(-Q, Q, 1)
    decay, beta = rng.integers(ONE//2, ONE+1, 2)
    taps = rng.integers(-ONE, ONE, (3, 1))
    y, nxt = conv3(history, v, taps)
    commit = step % 5 != 2
    words = [packed(q), packed(k), packed(v), decay, beta, packed(taps), packed(y), int(commit)]
    if commit:
        history = nxt
    for f in states:
        out, shadow = recurrent(states[f], q, k, v, decay, beta, f)
        words += [packed(out), packed(shadow, 32 if f == 16 else 64)]
        if commit:
            states[f] = shadow
    print(' '.join(format(x, 'x') for x in words))
