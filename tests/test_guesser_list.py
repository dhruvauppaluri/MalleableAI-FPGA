"""Another word list without compiling again: the patched program equals a fresh one, and gives the same guesses."""
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from compiler.fabric import FabricConfig
from compiler.guesser import GuesserReference
from compiler.guesser_list import BLOCK, ListRows, apply, patch, relist
from compiler.scaled_decoder import compile_scaled_decoder, spread_ports
from tests.test_live_guesses import workload

CONFIG = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
OPTIONS = dict(stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6, sides=3, batched=True, telemetry=True, joined=True, spans=True)
VOCAB, WORDS, WIDTH = 1024, 600, 64


def example():
    """A small model with a list of three groups of rows. Its words come from an embedding, as in the export."""
    spec, weights, _ = workload((20, 21, 3), 8, 24, 2)
    random = np.random.default_rng(5)
    spec, weights = dict(spec, vocab=VOCAB), dict(weights)
    old = np.asarray(weights['model.embed_tokens.weight'])
    weights['model.embed_tokens.weight'] = np.concatenate((old, random.normal(size=(VOCAB - len(old), WIDTH)) * old.std())).astype(old.dtype)
    embedding = np.asarray(weights['model.embed_tokens.weight'], dtype=np.float64)
    rows = ListRows(embedding, 0.5, [random.normal(size=(WIDTH, WIDTH)) for _ in range(2)])
    fixed = {name: random.normal(size=(WIDTH, WIDTH)) * 0.2 for name in ('hidden', 'token', 'gate', 'up', 'down')}
    fixed.update({'ahead.' + name: value[::-1] for name, value in fixed.items()}, **{'ahead.note': fixed['up'].T})
    fixed.update({prefix + name: np.ones(WIDTH) for prefix in ('', 'ahead.') for name in ('first', 'last')})

    def build(words):
        words = [int(w) for w in words]
        pair = [(embedding[words] / 0.5 @ out).astype(np.float32) for out in rows.outs]
        return GuesserReference({**fixed, 'words': pair[0], 'ahead.words': pair[1]}, words, 1 << 12, 1.5)
    order = random.permutation(VOCAB)
    first, spare = order[:WORDS].tolist(), order[WORDS:].tolist()
    second = list(first)
    for place, word in zip([0, 1, 255, 256, 300, 511, 512, 597, 598, 599], spare):
        second[place] = word
    second[5], second[590] = second[590], second[5]
    return spec, weights, rows, build, first, second


class GuesserListTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.weights, cls.rows, cls.build, cls.first, cls.second = example()

    def compile(self, guesser):
        return compile_scaled_decoder(self.spec, self.weights, (20, 21, 3), 8, CONFIG, guesser=guesser, **OPTIONS)

    def test_a_new_list_equals_a_fresh_guesser(self):
        old = type(self).build(self.first)
        before = old.matrices['words'][0].copy()
        new, fresh = relist(old, self.second, self.rows), type(self).build(self.second)
        self.assertEqual(new.words, fresh.words)
        for name in fresh.matrices:
            for a, b in zip(new.matrices[name], fresh.matrices[name]):
                np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(old.matrices['words'][0], before)
        self.assertEqual(old.words, self.first)

    def test_the_patched_program_equals_a_fresh_one(self):
        old, fresh = (self.compile(type(self).build(words)) for words in (self.first, self.second))
        image = bytearray(memoryview(old.memory).cast('B')) if not isinstance(old.memory, tuple) else bytearray(np.array(old.memory, dtype='<u4').tobytes())
        wanted = np.array(fresh.memory, dtype='<u4').tobytes()
        self.assertNotEqual(bytes(image), wanted)
        from dataclasses import replace
        old = replace(old, memory=memoryview(bytes(image)).cast('I'))
        new, writes = patch(old, self.second, self.rows)
        apply(image, writes)
        self.assertEqual(bytes(image), wanted)
        self.assertEqual((new.live, new.commands), (fresh.live, fresh.commands))
        self.assertLess(sum(len(data) for _, data in writes), len(image) // 2)
        self.assertEqual(patch(old, self.first, self.rows)[1], [])
        back, writes = patch(replace(new, memory=memoryview(bytes(image)).cast('I')), self.first, self.rows)
        apply(image, writes)
        self.assertEqual((bytes(image), back.live), (bytes(memoryview(old.memory).cast('B')), old.live))

    def test_rows_made_ready_are_the_same(self):
        ready = ListRows(self.rows.embedding, self.rows.spread, self.rows.outs).prepare()
        for a, b in zip(ready(self.second), self.rows(self.second)):
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])

    def test_refusals(self):
        old = type(self).build(self.first)
        for words in (self.first[:-1], self.first[:-1] + self.first[:1], self.first[:-1] + [-1]):
            with self.assertRaises(ValueError):
                relist(old, words, self.rows)

    def test_rows_of_two_beats(self):
        """A model wider than a beat of 1,024 bytes: only the places of the bytes differ, so a small stand-in for the program is enough."""
        width, count, record = 1536, 600, 4
        random = np.random.default_rng(6)
        rows = ListRows(random.normal(size=(VOCAB, width)), 0.5, [random.normal(size=(width, width)) * 0.02 for _ in range(2)])

        def image(words):
            """Both matrices as the compiler lays them out, then the records of all words and the guess table."""
            out, lists = b'', []
            for matrix, scales in rows(words):
                lists.append(len(out))
                beats = b''.join(scales[g:g + 256].astype('<u4').tobytes().ljust(1024, b'\0') + b''.join(row.tobytes().ljust(2048, b'\0') for row in matrix[g:g + 256])
                                 for g in range(0, count, 256))
                out += beats.ljust(-(-len(beats) // BLOCK) * BLOCK, b'\0')
            records = np.arange(VOCAB, dtype='<u4')
            return spread_ports(out) + records.tobytes() + records[words].tobytes(), lists, len(out) // 4
        words = random.permutation(VOCAB).tolist()
        first, second = words[:count], list(words[:count])
        for place, word in zip([0, 1, 255, 256, 599], words[count:]):
            second[place] = word
        (old, lists, records), (wanted, _, _) = image(first), image(second)
        live = SimpleNamespace(lists=lists, words=tuple(first), record_words=record // 4, records=records, spare=records + VOCAB + count)
        with mock.patch('compiler.guesser_list.replace', lambda value, **fields: SimpleNamespace(**{**vars(value), **fields})):
            new, writes = patch(SimpleNamespace(live=live, memory=old), second, rows)
        done = bytearray(old)
        apply(done, writes)
        self.assertNotEqual(old, wanted)
        self.assertEqual(bytes(done), wanted)
        self.assertEqual(new.live.words, tuple(second))


if __name__ == '__main__':
    unittest.main()
