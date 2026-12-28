"""Does the guesser take the same steps in software as it did on the card?

  python -m optimizer.serving.card_steps GUESSER.npz RESULTS_DIR REF.npz... --checkpoint DIR [--float] [--native LIB]

RESULTS_DIR holds the card's results of tools/f2/live_run.py for three lanes: TEXT-s3t.json with copied guesses and
TEXT-s3t-nocopy.json without. REF is ref-TEXT.npz of tools/f2/text_run.py. References made with --middle must give every
step exactly: position, tokens kept, kind and sources. With --float the states come from the floating-point model instead, as
they do in training and in the workload study; then only the number of steps is compared.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compiler.copied_guess import CopiedGuess
from optimizer.serving.guesser_export import load, three_lanes


def float_states(checkpoint, layers):
    """A function from token ids to the Q16 states that the guesser reads."""
    import torch
    from transformers import AutoModelForCausalLM
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model, kept = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float16).to(device).eval(), {}
    for layer in layers:
        model.model.layers[layer - 1].register_forward_hook(
            lambda module, inputs, output, layer=layer: kept.update({layer: output[0] if isinstance(output, tuple) else output}))

    def states(tokens):
        with torch.no_grad():
            kept['last'] = model.model(input_ids=torch.tensor([tokens], device=device)).last_hidden_state
        fixed = {name: np.rint(value.reshape(len(tokens), -1).float().cpu().numpy().astype(np.float64) * 65536) for name, value in kept.items()}
        return {'hidden' if name == 'last' else f'middle{name}': value.clip(-2**31, 2**31 - 1).astype(np.int32) for name, value in fixed.items()}
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('guesser', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('references', type=Path, nargs='+')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--float', action='store_true')
    parser.add_argument('--native', type=Path, help='library of sim/qwen_dot.cpp: the same numbers, faster')
    args = parser.parse_args()
    from safetensors import safe_open
    config = json.loads((args.checkpoint / 'config.json').read_text())
    with safe_open(next(args.checkpoint.glob('*.safetensors')), 'pt') as file:
        table = file.get_tensor('model.embed_tokens.weight').float().numpy()
    guesser = load(args.guesser, round(config['rms_norm_eps'] * (1 << 32)))
    if args.native:
        from sim.native_projection import native_projection
        guesser.native_projection = native_projection(args.native)
    states = float_states(args.checkpoint, guesser.middles) if args.float else None
    failed, total = 0, {}
    for path in args.references:
        data, text = dict(np.load(path)), path.stem.removeprefix('ref-')
        if states:
            data.update(states(data['prompt'].tolist() + data['picked'].tolist()[len(data['prompt']) - 1:-1]))
        for name in ('s3t', 's3t-nocopy'):
            card = [tuple(step) for step in json.loads((args.results / f'{text}-{name}.json').read_text())['runs'][0]['kinds']]
            copied = None if name.endswith('nocopy') else CopiedGuess(data['prompt'].tolist())
            steps = [tuple(step) for step in three_lanes(guesser, data, table, copied)]
            # The card takes one step more when only the last token is missing: a reference has no state after its last token.
            same = card[:len(steps)] == steps and len(card) - len(steps) in (0, 1)
            failed += not same and not args.float
            count = total.setdefault(name, [0, 0])
            count[0], count[1] = count[0] + len(card), count[1] + len(steps)
            where = '' if same else next((f', first at step {i}: card {a}, software {b}' for i, (a, b) in enumerate(zip(card, steps)) if a != b), '')
            print(f'{"same" if same else "differs"} {text} {name}: card {len(card)} steps, software {len(steps)}{where}', flush=True)
    for name, (card, steps) in total.items():
        print(f'total {name}: card {card} steps, software {steps} ({steps / card - 1:+.2%})')
    if failed:
        raise SystemExit(f'{failed} runs differ')


if __name__ == '__main__':
    main()
