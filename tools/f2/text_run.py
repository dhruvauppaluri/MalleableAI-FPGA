"""Exact references and card programs for real texts, plain or with guessed next tokens.

  reference TEXTS KIND OUT.npz   greedy decoding by the integer reference: tokens, caches and the
                                 last hidden state of every position
  program REF.npz OUT.run        the F2 program; --guesses gives one guess (or null) a position

TEXTS is a JSON object {kind: {prompt: [token ids]}}. A guess is only a second position in the
same step: the picked tokens and caches must equal the reference with any guesses.
"""
import argparse
from array import array
from dataclasses import replace
import json
from pathlib import Path
import pickle
import time

import numpy as np


def workload(args, length):
    from sim.qwen_checkpoint import load_qwen
    spec, weights = load_qwen(args.checkpoint, 28, length)
    if spec['d_ff'] > 4096:                        # the columns that a weight pass of the image takes (ADR-0029)
        from compiler.scaled_integer import split_feed_forward
        spec, weights = split_feed_forward(spec, weights, -(-spec['d_ff'] // 4096))
    spec.update(compact_tied=True, residual_projection=True, weight_correction=not args.plain_weights)
    if args.shifts:
        spec['kv_shifts'] = np.load(args.shifts)
    return spec, weights


def reference(args):
    from compiler.scaled_integer import ScaledIntegerDecoder
    from sim.native_projection import native_projection
    prompt = [int(t) for t in json.loads(args.texts.read_text())[args.kind]['prompt']]
    if args.prompt_tokens:
        prompt = prompt[:args.prompt_tokens]
    count = len(prompt) + args.decode_steps
    spec, weights = workload(args, count)
    if args.head_basis:
        spec['head_basis'] = np.load(args.head_basis)
    model = ScaledIntegerDecoder(spec, weights)
    if args.native:
        model.native_projection = native_projection(args.native)
    tokens, picked, hidden, middle, start = list(prompt), [], [], [], time.time()
    for position in range(count):
        logits, _ = model.step(tokens[position])
        picked.append(model.token if args.head_basis else int(np.argmax(logits)))
        hidden.append(np.asarray(model.trace['model.norm.weight']).reshape(-1))
        if args.middle:
            middle.append(np.asarray(model.trace[f'model.layers.{args.middle - 1}.output']).reshape(-1))
        if position + 1 >= len(prompt):
            tokens.append(picked[-1])
        model.trace.clear()
        model.projection_trace.clear()
        if position % 32 == 31:
            print(position + 1, 'of', count, round(time.time() - start), 's', flush=True)
    cache = np.array([[np.asarray(x) for x in entries] for entries in model.cache])
    np.savez(args.output, prompt=prompt, picked=picked, hidden=np.array(hidden, np.int32), cache=cache,
             plain=args.plain_weights, bytes=args.shifts is not None,
             **({f'middle{args.middle}': np.array(middle, np.int32)} if args.middle else {}))


def turns_of(text, prompt, count, guesses):
    """Steps of one request: prompt positions in pairs, then one position with or without a guess.

    text[p] is what position p reads. Returns the turns and a kind for every decode turn:
    0 no guess, 1 wrong guess, 2 right guess.
    """
    turns = [[(0, min(2, prompt - p))] for p in range(0, prompt, 2)]
    kinds, p = [], prompt
    while p < count:
        guess = guesses[p - prompt] if guesses and p + 2 <= count else None
        kind = 0 if guess is None else 1 + (guess == text[p + 1])
        turns.append([(0, 1 + (kind == 2)) + (() if guess is None else (int(guess),))])
        kinds.append(kind)
        p += 1 + (kind == 2)
    return turns, kinds


def program(args):
    from compiler.fabric import FabricConfig
    from compiler.scaled_decoder import compile_scaled_decoder
    from sim.scaled_decoder_fixture import apply_rings
    from tools.f2.run_card import interface
    data = np.load(args.reference)
    args.plain_weights = bool(data['plain'])
    if bool(data['bytes']) != (args.shifts is not None):
        raise SystemExit('the reference and this program disagree about the byte cache')
    prompt, picked = data['prompt'].tolist(), data['picked'].tolist()
    count, steps = len(picked), len(picked) - len(prompt)
    text = prompt + picked[len(prompt) - 1:]
    spec, weights = workload(args, count)
    if args.head_basis:                    # the card's check of every token shows a text the short list would change
        spec['head_basis'] = np.load(args.head_basis)
    turns, kinds = turns_of(text, len(prompt), count, json.loads(args.guesses.read_text())[args.policy] if args.guesses else None)
    built = compile_scaled_decoder(spec, weights, [prompt], [steps], FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv'),
                                   telemetry=True, stream_bytes=1024, seq_engine=True, capture_logits=False, turns=turns,
                                   pass_inputs=args.pass_inputs, sides=args.sides, batched=args.batched, joined=args.spans, spans=args.spans)
    first = len(prompt) - 1 if args.head_basis else 0          # a two-stage head picks nothing for earlier prompt positions
    expected = {f't{i}.token': (token,) for i, token in enumerate(picked) if i >= first}
    for layer, entries in enumerate(data['cache']):
        for name, rows in zip(('keys', 'values'), entries):
            expected[f'cache{layer}.{name}'] = rows.transpose(1, 0, 2).reshape(-1)
    if args.shifts:
        names = {name[3:]: span for name, span in built.observations.items()}
        expected = apply_rings((expected, [None] * 28, data['cache']), names, spec)
    expected = {f'r0.{name}': tuple(int(word) & 0xffffffff for word in words) for name, words in expected.items()}
    built = replace(built, memory=bytes(memoryview(array('I', built.memory)).cast('B')),
                    observations={name: span for name, span in built.observations.items() if name in expected})
    if built.observations.keys() != expected.keys():
        raise SystemExit('the program does not report every token and cache')
    with open(args.output, 'wb') as file:
        pickle.dump(dict(program=built, expected=expected, stream_bytes=1024, prompt=prompt, decode_steps=steps, turns=turns, kinds=kinds, version=6 if args.spans else 5 if args.head_basis else interface(args),
                         source=f'Qwen3 checkpoint, {args.reference.stem}, {args.policy or "no guesses"}'), file, protocol=5)
    print(args.output, 'tokens', steps, 'decode steps', len(kinds), 'right', kinds.count(2), 'wrong', kinds.count(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    first = commands.add_parser('reference')
    first.add_argument('texts', type=Path)
    first.add_argument('kind')
    first.add_argument('--prompt-tokens', type=int, help='use only the start of the prompt')
    first.add_argument('--decode-steps', type=int, default=160)
    first.add_argument('--native', type=Path)
    first.add_argument('--plain-weights', action='store_true')
    first.add_argument('--middle', type=int, help='also save the state after this layer, for a guesser that reads it')
    second = commands.add_parser('program')
    second.add_argument('reference', type=Path)
    second.add_argument('--guesses', type=Path)
    second.add_argument('--policy')
    second.add_argument('--pass-inputs', type=int, choices=(2, 4))
    second.add_argument('--sides', type=int, choices=(1, 2), default=1)
    second.add_argument('--batched', action='store_true')
    second.add_argument('--spans', action='store_true', help='joined passes and one attend for all heads (ADR-0025), needs interface 6')
    for each in (first, second):
        each.add_argument('output', type=Path)
        each.add_argument('--checkpoint', type=Path, required=True)
        each.add_argument('--shifts', type=Path)
        each.add_argument('--head-basis', type=Path, help='two-stage head (ADR-0024); a program then needs --batched')
    args = parser.parse_args()
    {'reference': reference, 'program': program}[args.command](args)


if __name__ == '__main__':
    main()
