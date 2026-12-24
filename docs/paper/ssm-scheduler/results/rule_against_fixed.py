"""Saving in price of the queue rule (k = 6) against every fixed setting, from request-study-card-costs.json."""
import json
from pathlib import Path

import numpy as np

results = json.loads(Path(__file__).with_name('request-study-card-costs.json').read_text())['results']
NAMES = ('always single', 'always shared', 'one prompt, one decode', 'prompts first')
for traffic, rows in results.items():
    rule = np.array([r['fixed -6'][0] for r in rows])
    fixed = np.array([[r[f'fixed {s}'][0] for r in rows] for s in range(4)])
    for name, price in (*zip(NAMES, fixed), ('best of each trace, in hindsight', fixed.min(0))):
        saving = 100 * (1 - rule / price)
        print(f'{traffic:7s} {name:33s} {saving.mean():6.2f} ± {1.96 * saving.std(ddof=1) / len(saving) ** 0.5:.2f}%')
