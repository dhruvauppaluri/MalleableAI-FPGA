"""Turn a guesser of short_study.py or guesser_train.py into the tensors of compiler/guesser.py, and check it.

  python -m optimizer.serving.guesser_export export MODEL.pt OUT.npz --checkpoint DIR [--words N] [--middle 21] [--second AHEAD.pt]
  python -m optimizer.serving.guesser_export rows MODEL.pt SECOND.pt ROWS.npz --checkpoint DIR     for another word list
  python -m optimizer.serving.guesser_export check GUESSER.npz REF.npz... --checkpoint DIR

`check` runs the exact integer guesser over references of tools/f2/text_run.py: the share of right
guesses, and the decode steps live guessing takes for each text. A guesser that reads the state after an
inner layer needs references made with the same --middle. `--second` adds the network of ahead_train.py (or the pair in MODEL.pt of user_memory.py) that guesses
the token after the guess (ADR-0027); `check` then also gives the steps of three lanes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compiler.copied_guess import CopiedGuess, outcome, plan
from compiler.guesser import GuesserReference

NAMES = dict(hidden='hidden', token='token', gate='gate', up='up', down='down')


def file_with(checkpoint, name='model.embed_tokens.weight'):
    """The file of a checkpoint, in one or several parts, that holds the tensor."""
    index = Path(checkpoint) / 'model.safetensors.index.json'
    return Path(checkpoint) / json.loads(index.read_text())['weight_map'][name] if index.exists() else next(Path(checkpoint).glob('*.safetensors'))


def embedding_of(checkpoint):
    from safetensors import safe_open
    with safe_open(file_with(checkpoint), 'pt') as file:
        return file.get_tensor('model.embed_tokens.weight').double().numpy()


def load(path, epsilon):
    data = np.load(path)
    return GuesserReference({name: data[name] for name in data.files if name not in ('ids', 'lead_scale')}, data['ids'], epsilon,
                            float(data['lead_scale']) if 'lead_scale' in data.files else 1.0)


def export(args):
    import torch
    saved = torch.load(args.model, weights_only=True)
    state = {name: value.double().numpy() for name, value in saved['state'].items()}
    embedding = embedding_of(args.checkpoint)
    spread = float(embedding.astype(np.float32).std(ddof=1))       # training divided the embedding by it
    ids = np.array(saved['words'][:args.words])

    def tensors_of(state):
        tensors = {name: state[f'{source}.weight'] for name, source in NAMES.items()}
        tensors['hidden'] = tensors['hidden'] / saved['scale']
        tensors['token'] = tensors['token'] / spread
        if 'middle.weight' in state:
            tensors[f'middle{args.middle}'] = state['middle.weight']
        tensors['words'] = embedding[ids] / spread @ state['out.weight']
        tensors.update(first=state['first.weight'], last=state['last.weight'])
        return tensors
    tensors = tensors_of(state)
    if args.second:
        found = torch.load(args.second, weights_only=True)
        pair = 'second' in found                       # both guessers in one file of user_memory.py
        if found['kind'] != 'none' if pair else found['memory']:
            raise SystemExit('the card has no memory unit for a guesser')
        second = {name: value.double().numpy() for name, value in found['second' if pair else 'state'].items()}
        tensors.update({'ahead.' + name: value for name, value in tensors_of(second).items()})
        tensors['ahead.note'] = second['guess.weight']
        # The integer scores leave out the trained factor: this many of them make one natural logarithm.
        tensors['lead_scale'] = 1 / state['scale']
    np.savez(args.output, ids=ids, **{name: np.asarray(value, dtype=np.float32) for name, value in tensors.items()})
    print(args.output, len(ids), 'words', *(['lead scale', float(tensors['lead_scale'])] if args.second else []))


def rows(args):
    """What compiler/guesser_list.py needs to make the rows of any word."""
    import torch
    first = torch.load(args.model, weights_only=True)
    second = torch.load(args.second, weights_only=True)
    spread = float(embedding_of(args.checkpoint).astype(np.float32).std(ddof=1))
    np.savez(args.output, spread=spread, first=first['state']['out.weight'].double().numpy(),
             second=second['second' if 'second' in second else 'state']['out.weight'].double().numpy())


def follow(guesses, text, start, count):
    """Steps of live guessing over text[start:start+count]; guesses[p] is for the token after p."""
    kinds, position = [], start
    while position < start + count:
        kinds.append((position, guesses[position] == text[position + 1]))
        position += 1 + kinds[-1][1]
    return kinds


def guesses_of(guesser, data, table):
    prompt, picked = data['prompt'].tolist(), data['picked'].tolist()
    text = prompt + picked[len(prompt) - 1:]
    return text, {p + 1: guesser.words[guesser.guess(data['hidden'][p], np.rint(table[text[p + 1]] * 65536).astype(np.int32),
                                                     {layer: data[f'middle{layer}'][p] for layer in guesser.middles})]
                  for p in range(len(prompt) - 1, len(picked) - 1)}


def three_lanes(guesser, data, table, copied=None, rule=None):
    """Steps of three lanes over a reference: (position, tokens kept, kind, source of lane B, of lane C)."""
    prompt, picked = data['prompt'].tolist(), data['picked'].tolist()
    text = prompt + picked[len(prompt) - 1:]
    words = np.rint(table[guesser.words] * 65536).astype(np.int32)
    kinds, position, end = [], len(prompt), len(picked)
    while position < end - 1:
        p = position - 1
        if copied is not None:
            for token in text[len(copied.text):position + 1]:
                copied.add(token)
        best, other, lead, ahead, *sure = guesser.guess_two(data['hidden'][p], np.rint(table[text[position]] * 65536).astype(np.int32),
                                                     {layer: data[f'middle{layer}'][p] for layer in guesser.middles}, words, **({'sure': True} if rule else {}))
        kind, *sources, second, third = plan(copied, guesser.words, guesser.lead, best, other, lead, ahead, *sure, **({'rule': rule} if rule else {}))
        kept, _ = outcome(kind, (text[position + 1], text[position + 2] if position + 2 < len(text) else None), second, third)
        copy = None if copied is None else copied.find()
        if copy is not None:
            copied.score(guesser.words[best] == text[position + 1], copy == text[position + 1])
        kinds.append((position, kept, kind, *sources))
        position += kept
    return kinds


def check(args):
    from sim.qwen_checkpoint import load_qwen
    spec, weights = load_qwen(args.checkpoint, 28, 8)
    table = weights['model.embed_tokens.weight']
    guesser = load(args.guesser, round(spec.get('rms_norm_eps', 1e-6) * 65536 * 65536))
    for path in args.references:
        data = np.load(path)
        text, guesses = guesses_of(guesser, data, table)
        start, count = len(data['prompt']), len(data['picked']) - len(data['prompt'])
        kinds = follow(guesses, text, start, count)
        right = np.mean([guesses[p] == text[p + 1] for p in range(start, start + count)])
        print(f'{path.stem}: right {right:.3f}, {count} tokens in {len(kinds)} steps, {count / len(kinds):.3f} a step', flush=True)
        if guesser.second:
            alone, copies = (three_lanes(guesser, data, table, copied) for copied in (None, CopiedGuess(data['prompt'].tolist())))
            print(f'{path.stem}: three lanes {count / len(alone):.3f} a step, with copies {count / len(copies):.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    first, second, third = (commands.add_parser(name) for name in ('export', 'check', 'rows'))
    third.add_argument('model', type=Path)
    third.add_argument('second', type=Path)
    third.add_argument('output', type=Path)
    first.add_argument('model', type=Path)
    first.add_argument('output', type=Path)
    first.add_argument('--words', type=int, default=4096)
    first.add_argument('--second', type=Path, help='the network that guesses the token after the guess')
    first.add_argument('--middle', type=int, default=21, help='the inner layer the model was trained with')
    second.add_argument('guesser', type=Path)
    second.add_argument('references', type=Path, nargs='+')
    for each in (first, second, third):
        each.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    {'export': export, 'check': check, 'rows': rows}[args.command](args)


if __name__ == '__main__':
    main()
