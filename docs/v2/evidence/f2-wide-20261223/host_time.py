# Time of one guess on the host CPU, one token at a time, with the output map multiplied out in advance.
import sys, time, torch
from optimizer.serving.draft import Guesser
S = {'head': (336, 0), 'gru': (256, 128), 'ssm': (272, 256)}
for threads in (1, 2, 4, 8):
    torch.set_num_threads(threads)
    for kind, (w, s) in S.items():
        torch.manual_seed(0); g = Guesser(kind, torch.randn(16120, 1024), w, s).eval()
        with torch.inference_mode():
            T = g.table @ g.out.weight; h, e = torch.randn(1024), torch.randn(1024); m = torch.zeros(max(s, 1)); a = torch.sigmoid(g.pole) if kind == 'ssm' else None; hid = torch.zeros(1, 1, s) if s else None; t = []
            for i in range(600):
                b = time.perf_counter(); x = g.norm(g.hidden(h) + g.token(e))
                if kind == 'ssm': m = a * m + (1 - a) * g.input(x); y = torch.cat((x, m))
                elif kind == 'gru': o, hid = g.memory(x[None, None], hid); y = torch.cat((x, o[0, 0]))
                else: y = x
                z = g.scale * (T @ g.last(x + g.mix(y))) + g.bias; p, k = (z - z.logsumexp(0)).max(0); p = float(p.exp()); t.append(time.perf_counter() - b)
        t = sorted(t[100:]); print(threads, 'threads', kind, 'median %.3f ms, 99%% %.3f ms' % (1e3 * t[250], 1e3 * t[495]))
