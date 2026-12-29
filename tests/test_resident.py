"""A program that stays on the card (ADR-0028). sim/resident_check.py runs it on the design."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch as patch_attribute

import numpy as np

from compiler.decoder import position_template
from compiler.f2_card import SLOT_BYTES
from compiler.guesser_list import apply, patch
from compiler.resident import Answer, Resident
from compiler.scaled_decoder import compile_scaled_decoder
from tests.test_guesser_list import CONFIG, example
from tests.test_live_guesses import workload
from tools.f2 import resident_run

OPTIONS = dict(stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6, sides=3, batched=True)
SYNC, ATTEND, APPEND = 5, 17, 18


def words_of(part):
    return [int.from_bytes(part[i:i + 16], 'little') for i in range(0, len(part), SLOT_BYTES)]


class ResidentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompt = (20, 21, 3, 9, 8)
        cls.spec, cls.weights, cls.guesser = workload(cls.prompt, 15, 24, 2, three=True)
        cls.program = compile_scaled_decoder(cls.spec, cls.weights, (0,), 63, CONFIG, guesser=cls.guesser, resident=True, **OPTIONS)
        cls.usual = compile_scaled_decoder(cls.spec, cls.weights, cls.prompt, 12, CONFIG, guesser=cls.guesser, **OPTIONS)

    def same(self, mine, usual):
        """The same commands at the same positions. Addresses differ: the two programs lay out their memory and scratch differently."""
        mine = words_of(mine)
        self.assertEqual([w & 255 for w in mine], [w & 255 for w in usual])
        for a, b in zip(mine, usual):
            for start, size in {ATTEND: ((16, 8), (80, 24)), APPEND: ((16, 8), (24, 24))}.get(a & 255, ()):      # layer; attended positions or place
                self.assertEqual(a >> start & (1 << size) - 1, b >> start & (1 << size) - 1)

    def test_steps_are_those_of_a_program_for_the_prompt(self):
        for (position, kind, behind), part in self.usual.live.steps.items():
            self.same(self.program.live.part((kind, behind), position), part)

    def test_prompt_parts(self):
        live = self.program.live
        for first, stop, names in ((0, 1, 1), (0, 5, 3), (2, 9, 3), (4, 12, 4), (10, 64, 20)):
            parts, syncs = live.prompt(first, stop)
            self.assertEqual((len(parts), syncs), (names, names))
            self.assertEqual([[w & 255 for w in words_of(p)].count(SYNC) for p in parts], [1] * names)
            places = [w >> 24 & 0xffffff for p in parts for w in words_of(p) if w & 255 == APPEND and w >> 16 & 255 == 0]
            self.assertEqual(places, list(range(first, stop)))
        for first, stop in ((3, 3), (0, 65), (-1, 2)):
            with self.assertRaises(ValueError):
                live.prompt(first, stop)

    def test_a_command_that_does_not_change_evenly_is_refused(self):
        position_template((2, 3, 9), [[p << 16 | 2] for p in (2, 3, 9)])
        for bad in ([[1 << 16], [2 << 16], [9 << 16]], [[1], [1], [1, 1]]):
            with self.assertRaises(AssertionError):
                position_template((2, 3, 9), bad)

    def test_illegal_builds(self):
        for bad in (dict(sides=2, pass_inputs=4), dict(telemetry=True), dict(guesser=None)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compile_scaled_decoder(self.spec, self.weights, (0,), 63, CONFIG, **{**OPTIONS, 'guesser': self.guesser, 'resident': True, **bad})
        with self.assertRaises(ValueError):
            Resident(None, self.usual)

    def test_another_word_list(self):
        spec, weights, rows, build, first, second = example()
        old, fresh = (compile_scaled_decoder(spec, weights, (0,), 31, CONFIG, guesser=build(words), resident=True, **OPTIONS) for words in (first, second))
        image = bytearray(np.array(old.memory, dtype='<u4').tobytes())
        new, writes = patch(replace(old, memory=memoryview(bytes(image)).cast('I')), second, rows)
        apply(image, writes)
        self.assertEqual(bytes(image), np.array(fresh.memory, dtype='<u4').tobytes())
        self.assertEqual((new.live.words, new.commands), (fresh.live.words, fresh.commands))

    def test_what_the_cache_still_holds(self):
        resident = object.__new__(Resident)
        resident._held, resident._loose = list(range(10, 20)), [4, 8]
        for prompt, kept in (([10, 11, 12, 99], 3), (list(range(10, 20)) + [1], 10), (list(range(10, 20)), 9), ([10, 11, 12, 13, 99], 3), ([10, 11, 12, 13, 14, 15, 16, 17, 99], 7), ([10], 0), ([5, 6], 0)):
            self.assertEqual(resident.kept(prompt), kept, prompt)


class FakeSession:
    """The tool's session without a card: the token after t is t + 1, and 7 ends an answer."""
    load_seconds, loads = 2.0, 0

    def __init__(self, args):
        type(self).loads += 1
        self.held, self.resident = [], self
        self.program = SimpleNamespace(live=SimpleNamespace(words=tuple(range(50)), capacity=200))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def person(self):
        return resident_run.Person(self, None)

    def forget(self):
        self.held = []

    def ask(self, prompt, tokens, *, copied, rule, words, stop):
        assert len(words) == 50 and set(prompt[-3:]) <= set(words)
        kept = 0
        while kept < min(len(self.held), len(prompt) - 1) and self.held[kept] == prompt[kept]:
            kept += 1
        text = [prompt[-1] + 1 + i for i in range(tokens + 2)]        # runs two past the end, as a step may
        self.held = prompt + text
        return Answer(text, [None] * tokens, kept, 100, (10,) * tokens, 0.01 * (len(prompt) - kept), 0.001)


class ToolTest(unittest.TestCase):
    def setUp(self):
        FakeSession.loads = 0
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.at = Path(self.folder.name)

    def run_tool(self, command, **fields):
        args = SimpleNamespace(output=self.at / 'out.json', repeat=2, **fields)
        with patch_attribute.object(resident_run, 'Session', FakeSession), redirect_stdout(StringIO()) as said:
            getattr(resident_run, command)(args)
        return said.getvalue()

    def test_day(self):
        (self.at / 'a.json').write_text(json.dumps([dict(name=f'r{i}', person=i % 2, kind='x', ids=[i, i + 1], answer=[i + 2, i + 3, i + 4]) for i in range(4)]))
        self.assertIn('PASS: 8 requests', self.run_tool('day', answers=self.at / 'a.json'))
        self.assertEqual(FakeSession.loads, 1)
        (self.at / 'a.json').write_text(json.dumps([dict(name='r', person=0, kind='x', ids=[1], answer=[2, 4])]))
        with self.assertRaisesRegex(SystemExit, 'FAIL'):
            self.run_tool('day', answers=self.at / 'a.json')

    def test_talks_and_their_check(self):
        (self.at / 't.json').write_text(json.dumps([dict(name='t', tokens=9, turns=[[1, 3], [20], [30, 31]])]))
        with patch_attribute.object(resident_run, 'STOP', (7,)):
            self.run_tool('talks', talks=self.at / 't.json')
        found = json.loads((self.at / 'out.json').read_text())
        text = found['texts']['t']
        self.assertEqual(text['prompt'][:7], [1, 3, 4, 5, 6, 7, 20])                 # the first answer ends at 7
        kept = {(r['arm'], r['turn']): r['kept'] for r in found['runs']}
        self.assertEqual((kept['kept', 1], kept['again', 1]), (6, 0))
        picked = np.array(text['prompt'][1:] + [0])
        for wrong in (0, 1):
            picked[text['spans'][0][0] - 1] += wrong
            np.savez(self.at / 't.npz', prompt=text['prompt'], picked=picked)
            with self.assertRaises(SystemExit) as end, redirect_stdout(StringIO()):
                resident_run.check(SimpleNamespace(output=self.at / 'out.json', refs=self.at))
            self.assertEqual(bool(end.exception.code), bool(wrong))


if __name__ == '__main__':
    unittest.main()
