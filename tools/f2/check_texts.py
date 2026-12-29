"""Compare what the card wrote without a reference (live_run open, day_run) with the exact references made afterwards.

  python -m tools.f2.check_texts REFS_DIR OUT.json...

REFS_DIR holds NAME.npz of text_run reference. Every token must be equal. Texts without a reference yet are counted, never passed over in silence.
"""
import json
from pathlib import Path
import sys

import numpy as np


def main():
    folder, texts, missing, wrong, tokens = Path(sys.argv[1]), {}, set(), [], 0
    for path in map(Path, sys.argv[2:]):
        found = json.loads(path.read_text())
        rows = [(r['name'], r['open']) for r in found if 'open' in r] if isinstance(found, list) else [(found['source'].removesuffix('-new').removesuffix('-today'), found['text'])]
        for name, text in rows:
            texts.setdefault(name, []).append((path.name, text))
    for name, made in sorted(texts.items()):
        if not (folder / f'{name}.npz').exists():
            missing.add(name)
            continue
        data = np.load(folder / f'{name}.npz')
        right = data['picked'].tolist()[len(data['prompt']) - 1:]
        for source, text in made:
            count = min(len(text), len(right))
            if count < len(text):
                wrong.append(f'{name} in {source}: the reference has only {count} of {len(text)} tokens')
            elif text != right[:count]:
                wrong.append(f'{name} in {source}: token {next(i for i in range(count) if text[i] != right[i])} differs')
            tokens += count
    print(f"{len(texts) - len(missing)} texts checked, {tokens} tokens; {len(wrong)} wrong; {len(missing)} without a reference yet")
    print(*wrong, sep='\n')
    raise SystemExit(bool(wrong or missing))


if __name__ == '__main__':
    main()
