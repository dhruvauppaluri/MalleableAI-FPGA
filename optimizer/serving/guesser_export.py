"""Turn a guesser of short_study.py or guesser_train.py into the tensors of compiler/guesser.py, and check it.

  python -m optimizer.serving.guesser_export export MODEL.pt OUT.npz --checkpoint DIR [--words N] [--middle 21]
  python -m optimizer.serving.guesser_export check GUESSER.npz REF.npz... --checkpoint DIR

`check` runs the exact integer guesser over references of tools/f2/text_run.py: the share of right
guesses, and the decode steps live guessing takes for each text. A guesser that reads the state after an
inner layer needs references made with the same --middle.
"""
import argparse
from pathlib import Path

import numpy as np

from compiler.guesser import MATRICES, NORMS, GuesserReference

NAMES = dict(hidden='hidden', token='token', gate='gate', up='up', down='down')


def embedding_of(checkpoint):
    from safetensors import safe_open
    with safe_open(next(Path(checkpoint).glob('*.safetensors')), 'pt') as file:
        return file.get_tensor('model.embed_tokens.weight').double().numpy()


def load(path, epsilon):
    data = np.load(path)
    return GuesserReference({name: data[name] for name in data.files if name != 'ids'}, data['ids'], epsilon)


def export(args):
    import torch
    saved = torch.load(args.model, weights_only=True)
    state = {name: value.double().numpy() for name, value in saved['state'].items()}
    embedding = embedding_of(args.checkpoint)
    spread = float(embedding.astype(np.float32).std(ddof=1))       # training divided the embedding by it
    ids = np.array(saved['words'][:args.words])
    tensors = {name: state[f'{source}.weight'] for name, source in NAMES.items()}
    tensors['hidden'] = tensors['hidden'] / saved['scale']
    tensors['token'] = tensors['token'] / spread
    if 'middle.weight' in state:
        tensors[f'middle{args.middle}'] = state['middle.weight']
    tensors['words'] = embedding[ids] / spread @ state['out.weight']
    tensors.update(first=state['first.weight'], last=state['last.weight'])
    np.savez(args.output, ids=ids, **{name: value.astype(np.float32) for name, value in tensors.items()})
    print(args.output, len(ids), 'words')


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    first, second = commands.add_parser('export'), commands.add_parser('check')
    first.add_argument('model', type=Path)
    first.add_argument('output', type=Path)
    first.add_argument('--words', type=int, default=4096)
    first.add_argument('--middle', type=int, default=21, help='the inner layer the model was trained with')
    second.add_argument('guesser', type=Path)
    second.add_argument('references', type=Path, nargs='+')
    for each in (first, second):
        each.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    {'export': export, 'check': check}[args.command](args)


if __name__ == '__main__':
    main()
