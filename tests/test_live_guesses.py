"""Guesses made by the program itself (ADR-0023)."""
import unittest

import numpy as np

from compiler.fabric import FabricConfig
from compiler.copied_guess import CopiedGuess, StepRule, outcome, plan
from compiler.guesser import LEAD, MATRICES, GuesserReference
from compiler.scaled_decoder import compile_scaled_decoder
from compiler.scaled_integer import ScaledIntegerDecoder
from sim.scaled_decoder_fixture import byte_cache
from tests.test_fabric_decode import _spec, synthetic_weights

CONFIG = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
SYNC = 5
# Prompt, tokens, words of the guesser, KV heads. sim/live_guess_check.py runs them on the design.
CASES = (((20, 21, 3), 12, 24, 2), ((12, 25, 28, 1), 12, 24, 2), ((6, 13), 14, 24, 1), ((9, 8, 30, 2, 17), 12, 24, 1))


def guess_after(guesser, model, token):
    """The guess for what follows the token that `model` just picked."""
    return guesser.guess(model.trace['model.norm.weight'], model.constants['model.embed_tokens.weight'][token],
                         {layer: model.trace[f'model.layers.{layer - 1}.output'] for layer in guesser.middles})


def workload(prompt=(1, 7, 11, 3), steps=12, words=20, kv_heads=1, vocab=32, two_stage=False, middles=(), head_dim=32, n_heads=2, three=False):
    """A synthetic model with a byte cache, and a guesser that is right about half the time."""
    spec = _spec(n_layers=2, d_model=64, d_ff=96, n_heads=n_heads, n_kv_heads=kv_heads, head_dim=head_dim, vocab=vocab, seq=64)
    spec.update(qk_norm=True, residual_projection=True, weight_correction=False, compact_tied=True,
                tie_word_embeddings=True)
    weights = synthetic_weights(spec)
    weights.pop('lm_head.weight', None)
    random = np.random.default_rng(3)
    # Stronger layers: the text of the plain synthetic model repeats one token.
    weights = {name: np.array(value) * (4 if '_proj' in name else 1) for name, value in weights.items()}
    byte_cache(spec, weights, list(prompt), steps)
    if two_stage:                                  # few directions, so the short list matters
        spec['head_basis'] = np.linalg.qr(random.normal(size=(64, 64)))[0][:, :40] @ random.normal(size=(40, 256)) / 16
    tensors = {name: random.normal(size=(words if name == 'words' else 64, 64)) * 0.2 for name in MATRICES}
    tensors.update(first=np.ones(64), last=np.linspace(0.5, 1.5, 64))
    tensors.update({f'middle{layer}': random.normal(size=(64, 64)) * 0.2 for layer in middles})
    order = [int(w) for w in random.permutation(vocab)[:words]]
    model = ScaledIntegerDecoder(spec, weights)
    guesser = GuesserReference(tensors, order, model.epsilon)
    # Fit the scores of the words to wanted guesses at the positions of this very text.
    inputs, text = [], list(prompt)
    for position in range(len(prompt) + steps):
        model.step(text[position])
        if position + 1 >= len(prompt):
            text.append(model.token)
            guess_after(guesser, model, text[-1])
            inputs.append(guesser.trace['last'] / 65536)
    wanted = [order.index(token) if token in order and random.random() < 0.6 else int(random.integers(words))
              for token in text[len(prompt) + 1:]]
    scores = np.eye(words)[wanted]
    if three:                                      # some wrong guesses have the right word as their close second
        for row, token in zip(scores, text[len(prompt) + 1:]):
            if token in order and random.random() < 0.7:
                row[order.index(token)] = max(row[order.index(token)], 0.8)
    tensors['words'] = (np.linalg.pinv(np.array(inputs[:len(wanted)]), rcond=1e-3) @ scores).T
    if three:                                      # a second guesser, right about half the time after a right guess
        extra = {name: random.normal(size=np.shape(value)) * 0.2 for name, value in tensors.items() if name not in ('first', 'last')}
        extra.update(first=np.ones(64), last=np.linspace(1.5, 0.5, 64), note=random.normal(size=(64, 64)) * 0.2)
        tensors.update({'ahead.' + name: value for name, value in extra.items()})
        first = GuesserReference(tensors, order, model.epsilon)
        model, inputs, leads = ScaledIntegerDecoder(spec, weights), [], []
        for position in range(len(prompt) + steps):
            model.step(text[position])
            if position + 1 >= len(prompt):
                leads.append(look_after(first, model, text[position + 1])[2])
                inputs.append(first.trace['ahead.last'] / 65536)
        wanted = [order.index(token) if token in order and random.random() < 0.7 else int(random.integers(words))
                  for token in text[len(prompt) + 2:]]
        tensors['ahead.words'] = (np.linalg.pinv(np.array(inputs[:len(wanted)]), rcond=1e-3) @ np.eye(words)[wanted]).T
        # A threshold in the middle of the leads, so that both kinds of step occur.
        return spec, weights, GuesserReference(tensors, order, model.epsilon, lead_scale=float(np.median(leads)) / LEAD)
    return spec, weights, GuesserReference(tensors, order, model.epsilon)


def look_after(guesser, model, token):
    """guess_two for what follows the token that `model` just picked."""
    table = model.constants['model.embed_tokens.weight']
    return guesser.guess_two(model.trace['model.norm.weight'], table[token],
                             {layer: model.trace[f'model.layers.{layer - 1}.output'] for layer in guesser.middles}, table[guesser.words], sure=True)


def random_rule(guesser, seed):
    """A StepRule of random entries, with edges around the leads that occur."""
    draw = np.random.default_rng(seed)
    edges = [0.5 * guesser.lead / 65536, guesser.lead / 65536, 2 * guesser.lead / 65536]
    return StepRule(edges, edges, draw.integers(StepRule.KINDS, size=(4, 5, 2, 4)).tolist())


def expected_three(spec, weights, guesser, prompt, tokens, copied=None, rule=None):
    """The text of plain greedy decoding, the steps of three lanes over it, and the positions of cache places."""
    model = ScaledIntegerDecoder(spec, weights)
    text, looks = list(prompt), {}
    for position in range(len(prompt) + tokens + 2):
        model.step(text[position])
        if position + 1 >= len(prompt):
            text.append(model.token)
            looks[position + 1] = look_after(guesser, model, text[-1])
    kinds, position, places, behind = [], len(prompt), list(range(len(prompt))), False
    while position < len(prompt) + tokens:
        if copied is not None:
            for token in text[len(copied.text):position + 1]:
                copied.add(token)
        best, other, lead, ahead, sure = looks[position]
        kind, *sources, second, third = plan(copied, guesser.words, guesser.lead, best, other, lead, ahead, sure, rule)
        # Lane A picks the true next token, lane B the one after it if its guess was right.
        kept, lane = outcome(kind, (text[position + 1], text[position + 2]), second, third)
        copy = None if copied is None else copied.find()
        if copy is not None:
            copied.score(guesser.words[best] == text[position + 1], copy == text[position + 1])
        kinds.append((position, kept, kind, *sources))
        if behind:
            places[position - 1] = position        # A took the free place
        else:
            places.append(position)
        if kept > 1:
            places += [None, position + 1] if lane == 2 and kept == 2 else [position + 1]
        if kept > 2:
            places.append(position + 2)
        behind = kind == 'fork' and lane == 2
        position += kept
    return text[len(prompt):], kinds, model, places


def expected_run(spec, weights, guesser, prompt, tokens, copied=None):
    """The text of plain greedy decoding and the steps live guessing takes over it."""
    model = ScaledIntegerDecoder(spec, weights)
    text, guesses = list(prompt), {}
    for position in range(len(prompt) + tokens):
        model.step(text[position])
        if position + 1 >= len(prompt):
            text.append(model.token)
            guesses[position + 1] = guesser.words[guess_after(guesser, model, text[-1])]
    kinds, position = [], len(prompt)
    while position < len(prompt) + tokens:         # guesses[p] is for the token after position p
        network = guess = guesses[position]
        if copied is not None:
            for token in text[len(copied.text):position + 1]:
                copied.add(token)
            copy = copied.find()
            if copy is not None:
                guess = copy if copied.better else guess
                copied.score(network == text[position + 1], copy == text[position + 1])
        right = guess == text[position + 1]
        kinds.append((position, right, guess != network))
        position += 1 + right
    return text[len(prompt):], kinds, model


class LiveProgramTests(unittest.TestCase):
    def build(self, prompt, steps=6, **options):
        spec, weights, guesser = workload(prompt)
        return compile_scaled_decoder(spec, weights, list(prompt), steps, CONFIG, **{**dict(
            stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=4, sides=2, batched=True,
            telemetry=True, guesser=guesser), **options})

    def test_a_step_for_every_position(self):
        for prompt in ((1, 7, 11, 3), (1, 7, 11)):
            program = self.build(prompt)
            self.assertEqual(sorted(program.live.steps), list(range(len(prompt), len(prompt) + 5)))
            self.assertEqual(program.live.paired, len(prompt) % 2 == 0)
            for part in (program.commands, *program.live.steps.values()):
                self.assertEqual(part[-1] & 255, SYNC)
            self.assertEqual([sum(c & 255 == SYNC for c in part) for part in program.live.steps.values()], [1] * 5)
            self.assertFalse(any(c & 255 == SYNC for part in program.live.starts for c in part))
            self.assertEqual(len(program.telemetry), program.prefill_syncs)

    def test_starts_differ_in_one_address(self):
        wrong, right = self.build((1, 7, 11, 3)).live.starts
        self.assertEqual(len(wrong), len(right))
        self.assertEqual(sum(a != b for a, b in zip(wrong, right)), 1)

    def test_copied_guess(self):
        copied = CopiedGuess([5, 6, 7, 8, 5, 6])
        self.assertEqual(copied.find(), 7)
        self.assertFalse(copied.better)
        copied.score(False, True)
        self.assertTrue(copied.better)
        copied.add(9)
        self.assertIsNone(copied.find())           # 6, 9 is new, and one token is not enough

    def test_illegal_builds(self):
        for options in (dict(sides=1), dict(batched=False), dict(capture_logits=True), dict(decode_steps=1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.build((1, 7), **{'steps': options.pop('decode_steps', 6), **options})


class ThreeLaneTests(unittest.TestCase):
    def test_every_outcome_occurs(self):
        seen = set()
        for prompt, tokens, words, kv_heads in CASES:
            spec, weights, guesser = workload(prompt, tokens + 3, words, kv_heads, three=True)
            for copied in (None, CopiedGuess(prompt)):
                text, kinds, _, places = expected_three(spec, weights, guesser, prompt, tokens, copied)
                self.assertEqual(sum(kept for _, kept, *_ in kinds), kinds[-1][0] + kinds[-1][1] - len(prompt))
                self.assertEqual(sorted(p for p in places if p is not None), list(range(kinds[-1][0] + kinds[-1][1])))
                seen.update((kept, kind) for _, kept, kind, *_ in kinds)
                seen.update(source for step in kinds for source in step[3:])
                seen.update('late' for a, b in zip(places, places[1:]) if a and b and b < a)
        self.assertEqual(seen, {(1, 'chain'), (2, 'chain'), (3, 'chain'), (1, 'fork'), (2, 'fork'),
                                'guess', 'other', 'ahead', 'copy', 'copy2', 'late'})

    def test_a_rule_changes_the_steps_and_never_the_text(self):
        prompt, tokens, words, kv_heads = CASES[0]
        spec, weights, guesser = workload(prompt, tokens + 3, words, kv_heads, three=True)
        text, usual, _, _ = expected_three(spec, weights, guesser, prompt, tokens, CopiedGuess(prompt))
        found = [expected_three(spec, weights, guesser, prompt, tokens, CopiedGuess(prompt), random_rule(guesser, seed)) for seed in range(4)]
        self.assertTrue(all(other[0] == text for other in found))
        self.assertTrue(any(other[1] != usual for other in found))

    def test_rule_places(self):
        table = np.zeros((2, 5, 2, 2), int)
        table[1, 0, 0, 1], table[0, 3, 0, 0], table[0, 4, 1, 0], table[0, 1, 0, 0] = 1, 3, 2, 3
        rule, words = StepRule([1.0], [1.0], table.tolist()), [7, 8, 9]
        low, high = 65535, 65536
        def step(text, lead, sure, better=False):
            copied = CopiedGuess(text)
            if better:
                copied.score(False, True)
            return plan(copied, words, 0, 0, 1, lead, 2, sure, rule)
        self.assertEqual(step([1], high, low), ('chain', 'guess', 'ahead', 7, 9))
        self.assertEqual(step([1], high, high), ('fork', 'guess', 'other', 7, 8))
        self.assertEqual(step([5, 6, 4, 5, 6], low, low), ('fork', 'copy', 'guess', 4, 7) if CopiedGuess([5, 6, 4, 5, 6]).find(4) is None else ('chain', 'guess', 'ahead', 7, 9))
        self.assertEqual(step([5, 6, 4, 3, 5, 6], low, low, True), ('chain', 'copy', 'copy2', 4, 3))
        # The copy is the guess itself: there is no other candidate in it, so the runner-up is the second.
        self.assertEqual(step([5, 6, 7, 5, 6], low, low)[0], 'fork' if CopiedGuess([5, 6, 7, 5, 6]).find(7) is None else 'chain')
        for bad in (table[:1], table[:, :4], table + 4):
            with self.assertRaises(ValueError):
                StepRule([1.0], [1.0], bad.tolist())

    def test_parts_of_the_program(self):
        prompt = (20, 21, 3)
        spec, weights, guesser = workload(prompt, 15, 24, 2, three=True)
        options = dict(stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6, sides=3, batched=True,
                       telemetry=True, guesser=guesser)
        live = compile_scaled_decoder(spec, weights, list(prompt), 10, CONFIG, **options).live
        self.assertEqual(len(live.starts), 15)
        self.assertEqual({key for key in live.steps if key[0] == 4}, {(4, 'chain', False), (4, 'fork', False)})
        self.assertEqual({key[1:] for key in live.steps if key[0] == 5}, {(k, b) for k in ('chain', 'fork') for b in (False, True)})
        self.assertEqual([sum(c & 255 == SYNC for c in part) for part in live.steps.values()], [1] * len(live.steps))
        self.assertFalse(any(c & 255 == SYNC for part in live.starts.values() for c in part))
        for bad in (dict(pass_inputs=4), dict(sides=2), dict(batched=False)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compile_scaled_decoder(spec, weights, list(prompt), 10, CONFIG, **{**options, **bad})


if __name__ == '__main__':
    unittest.main()
