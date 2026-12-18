from copy import deepcopy
from pathlib import Path
import unittest

from verification.kv_evidence import check, validate_records


ROOT = Path(__file__).resolve().parents[1] / 'docs/v2/evidence'


class KVStudy(unittest.TestCase):
    def test_pilot(self):
        rows = check(ROOT / 'qwen3-correction', validation=False)
        self.assertEqual(rows[-1]['fallback'], [3, 14, 25])
        splits = {row['split']: row['split_sha256'] for row in rows}
        with self.assertRaises(ValueError):
            validate_records(rows, splits, validation=True)
        with self.assertRaises(ValueError):
            validate_records(rows[:-1], splits, validation=False)
        for index, mutation in [(1, dict(factors=['A1', 'A2'])), (2, dict(matches=0)),
                                (3, dict(seq_read_beats=0)), (4, dict(checkpoint={})),
                                (5, dict(factors=[])), (6, dict(layer_relative_l2=[0]*28)),
                                (7, dict(fallback=[])), (7, dict(split='fallback-calibration'))]:
            damaged = deepcopy(rows)
            damaged[index].update(mutation)
            with self.subTest(index=index, mutation=mutation), self.assertRaises(ValueError):
                validate_records(damaged, splits, validation=False)

    def test_expanded_validation(self):
        rows = check(ROOT / 'kv-validation')
        self.assertEqual(rows[-1]['fallback'], [3, 14])
        self.assertEqual(rows[-1]['factors'], ['A1', 'A2', 'A3', 'A4'])
        splits = {row['split']: row['split_sha256'] for row in rows}
        for mutation in (dict(targets=10, matches=10), dict(validation=False),
                         dict(residual_projection=False), dict(native_sha256='changed'),
                         dict(tokenizers='changed'), dict(fallback=[3, 14, 25])):
            damaged = deepcopy(rows)
            damaged[-1].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_records(damaged, splits, validation=True)
