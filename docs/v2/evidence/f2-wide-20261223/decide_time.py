# Time of one scheduling decision on the host, for each kind of model (numpy, one at a time).
import time, numpy as np
from optimizer.serving import study as S
from optimizer.serving import queue as Q
for kind in ('linear', 'mlp', 'gru', 'ssm'):
    w = S.Model(kind, 0).export(); f = S.policy(kind, w, 1.0); x = np.random.default_rng(0).random(S.INPUTS - 1); t = []
    for i in range(20000):
        a = time.perf_counter(); f(None, x); t.append(time.perf_counter() - a)
    t = np.sort(t[1000:]) * 1e6; print(kind, 'parameters', sum(v.size for v in w.values()), 'median %.1f us, 99%% %.1f us' % (t[len(t)//2], t[int(.99*len(t))]))
