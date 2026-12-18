"""Verify frozen validation evidence without rescoring consumed documents."""
import hashlib
import json
import unittest
from pathlib import Path

from malleable.llm.quality import MIN_RELEASE_TARGETS, gate

ROOT = Path(__file__).resolve().parents[1] / 'docs/v2/evidence/qwen3-correction'


class QualityEvidence(unittest.TestCase):
    def test_validation(self):
        result = json.loads((ROOT / 'validation.json').read_text())
        data = (ROOT / 'validation.txt').read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        self.assertEqual(digest, (ROOT / 'validation.sha256').read_text().split()[0])
        self.assertEqual(digest, result['split_sha256'])
        docs = [line.strip() for line in data.decode().splitlines() if line.strip()]
        self.assertEqual(len(set(docs)), result['documents'])
        self.assertEqual(len(docs), result['documents'])
        for path in ROOT.glob('*.txt'):
            if path.name != 'validation.txt':
                self.assertTrue(set(docs).isdisjoint(line.strip() for line in path.read_text().splitlines()))
        self.assertIs(result['residual_projection'], True)
        self.assertGreaterEqual(result['targets'], MIN_RELEASE_TARGETS)
        measured = gate(result['float_nll'], result['q16_nll'], result['matches'] / result['targets'])
        self.assertTrue(measured['passed'])
        for key, value in measured.items():
            self.assertEqual(result[key], value)
