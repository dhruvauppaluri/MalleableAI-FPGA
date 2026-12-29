"""Speed of two arms of tools/f2/users_card.sh.   python -m tools.f2.users_table OUT_DIR [PREFIX | -PREFIX]   (-user: every text but the users')"""
import json
from pathlib import Path
import statistics
import sys

import numpy as np

folder, want = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else ''
rows, first = [], []
for path in sorted(folder.glob('*-new.json')):
    name = path.name[:-9]
    if not (folder / f'{name}-today.json').exists() or name.startswith(want.lstrip('-')) == want.startswith('-') and want:
        continue
    row = [name]
    for arm in ('today', 'new'):
        report = json.loads((folder / f'{name}-{arm}.json').read_text())
        run = sorted(report['runs'], key=lambda r: r['cycles'])[len(report['runs']) // 2]
        row += [run['tokens'], run['cycles'] / report['clock_hz'], len(run['kinds'])]
        first.append(1000 * run['prompt_cycles'] / report['clock_hz'])
    rows.append(row)
x = np.array([r[1:] for r in rows], dtype=float)
def rate(x):
    return x[:, 0].sum() / x[:, 1].sum(), x[:, 3].sum() / x[:, 4].sum()
draw = np.random.default_rng(0)
gains = [b / a - 1 for a, b in (rate(x[draw.integers(len(x), size=len(x))]) for _ in range(10000))]
a, b = rate(x)
for name, *v in rows:
    print(f'{name:14} {v[0] / v[1]:6.1f} {v[3] / v[4]:6.1f} {100 * (v[3] / v[4] / (v[0] / v[1]) - 1):+5.1f}%  steps {v[2]} {v[5]}')
print(f'{len(rows)} texts: today {a:.1f}, new {b:.1f} tokens/s, {100 * (b / a - 1):+.1f}% [{100 * np.percentile(gains, 2.5):+.1f}, {100 * np.percentile(gains, 97.5):+.1f}]; '
      f'steps {x[:, 2].sum():.0f} {x[:, 5].sum():.0f}; first token {statistics.median(first):.0f} ms (median)')
