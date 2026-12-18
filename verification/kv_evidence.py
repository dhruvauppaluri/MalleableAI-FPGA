"""Check the ADR-0013 record sequence without any inference."""
import hashlib
import json
import math
from pathlib import Path

from malleable.llm.quality import gate, MIN_RELEASE_TARGETS


LABELS = ('Q16', 'A1', 'A2', 'A3', 'A4', 'C1', 'C2-calibration', 'C2')
SPLITS = ('factors', 'fallback-calibration', 'fallback-validation')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_records(records, splits, *, validation):
    require([row['label'] for row in records] == list(LABELS), 'incomplete or reordered study')
    baseline = records[0]
    identity = ['checkpoint', 'sources', 'manifest_sha256']
    if validation:
        identity.extend(('torch', 'numpy', 'transformers', 'tokenizers', 'native_sha256'))
    passed = []
    for index, row in enumerate(records):
        label = row['label']
        split = SPLITS[max(0, index - 5)]
        require(row['split'] == split and row['split_sha256'] == splits[split], 'wrong split')
        require(all(row.get(k) and row[k] == baseline.get(k) for k in identity), 'inconsistent provenance')
        require(row['seq_read_beats'] is None, 'host run reported hardware traffic')
        count, matches = row['targets'], row['matches']
        require(type(count) is int and type(matches) is int and 0 <= matches <= count
                and count > 0, 'invalid target counts')
        if validation:
            require(row.get('validation') is True and row.get('residual_projection') is True
                    and count >= MIN_RELEASE_TARGETS, 'invalid validation run')
        if split == 'factors':
            require(count == baseline['targets'] and row['float_nll'] == baseline['float_nll'],
                    'different factor reference')
        values = gate(row['float_nll'], row['q16_nll'], matches / count)
        require(all(row[k] == value for k, value in values.items())
                and type(row['passed']) is bool, 'gate mismatch')
        if index == 0:
            require(row['passed'] and row['factors'] == [], 'invalid baseline')
        elif index <= 4:
            require(row['factors'] == [label], 'factor isolation')
            if row['passed']:
                passed.append(label)
        else:
            require(row['factors'] == passed, 'incorrect combined factors')
        if label != 'C2':
            require(row['fallback'] == [], 'early fallback')
    errors = records[-2]['layer_relative_l2']
    require(len(errors) == 28 and all(math.isfinite(x) and x >= 0 for x in errors),
            'invalid calibration')
    expected = [i for i, error in enumerate(errors) if error > .01]
    require(records[-1]['fallback'] == expected, 'fallback differs from calibration')


def check(directory: Path, *, validation=True):
    manifest = (directory/'pilot.sha256').read_bytes()
    splits, documents = {}, set()
    for line in manifest.decode().splitlines():
        expected, filename = line.split(maxsplit=1)
        path = directory / Path(filename).name
        require(path.stem in SPLITS and path.stem not in splits, 'invalid split name')
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, 'changed split')
        rows = [x.strip() for x in data.decode().splitlines() if x.strip()]
        require(rows and len(set(rows)) == len(rows) and documents.isdisjoint(rows),
                'overlapping documents')
        documents.update(rows)
        splits[path.stem] = expected
    require(set(splits) == set(SPLITS), 'missing split')
    lines = (directory/'ablations.jsonl').read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in lines]
    validate_records(records, splits, validation=validation)
    require(records[0]['manifest_sha256'] == hashlib.sha256(manifest).hexdigest(),
            'manifest hash mismatch')
    if validation:
        selection = json.loads((directory/'selection.json').read_text())
        require(hashlib.sha256(b''.join(lines[:-1])).hexdigest() == selection['prefix_sha256'],
                'pre-confirmation records changed')
        require(all(records[-1][k] == selection[k] for k in ('factors', 'fallback')),
                'confirmation differs from frozen selection')
        pins = json.loads((directory/'provenance.json').read_text())
        for key in ('sources', 'native_sha256', 'checkpoint', 'manifest_sha256',
                    'numpy', 'torch', 'tokenizers', 'transformers'):
            require(records[0][key] == pins[key], 'wrong ' + key)
        for row in records:
            require(row['targets'] == pins['targets'][row['split']], 'wrong target count')
    return records
