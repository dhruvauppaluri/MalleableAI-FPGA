"""Trace the scale contract on calibration text; never consume acceptance data."""
import argparse
import json
from pathlib import Path
import numpy as np
import sentencepiece
from compiler.scaled_integer import Q, ScaledIntegerDecoder
from malleable.llm.fabric_execute import FabricEngine
from sim.validate_v2_checkpoint import CALIBRATION, CHECKPOINT_SHA, load_checkpoint
from sim.validate_v2_numerics import FloatDecoder, integer_step, nll


class TracedFloatDecoder(FloatDecoder):
    def __init__(self, spec, weights):
        super().__init__(spec, weights)
        self.trace = {}
        self.names = {id(value): name for name, value in self.weights.items()}

    def project(self, name, value):
        result = super().project(name, value)
        self.trace[name] = result.copy()
        return result

    def norm(self, value, gain, epsilon=1e-6):
        result = super().norm(value, gain, epsilon)
        self.trace[self.names[id(gain)]] = result.copy()
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('--output', type=Path, default=Path('build/v2_scale_trace.json'))
    args = parser.parse_args()
    spec, weights = load_checkpoint(args.checkpoint)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(args.tokenizer))
    rows = []
    for document in CALIBRATION:
        floating = TracedFloatDecoder(spec, weights)
        legacy = FabricEngine(spec, weights)
        scaled = ScaledIntegerDecoder(spec, weights)
        tokens = tokenizer.encode(document, add_bos=True)
        for token, target in zip(tokens, tokens[1:]):
            reference, reference_layers = floating.step(token)
            old, old_layers = integer_step(legacy, token)
            candidate, candidate_layers = scaled.step(token)
            candidate = candidate / Q
            layer_metrics = []
            for old_layer, fixed, fp in zip(old_layers, candidate_layers, reference_layers):
                old_layer = np.asarray(old_layer)
                fitted_scale = float(old_layer @ fp / max(1, old_layer @ old_layer))
                layer_metrics.append({
                    'legacy_mae_after_oracle_scale': float(np.mean(np.abs(old_layer * fitted_scale - fp))),
                    'legacy_zero_fraction': float(np.mean(old_layer == 0)),
                    'legacy_saturated_fraction': float(np.mean((old_layer == -128) | (old_layer == 127))),
                    'scaled_mae': float(np.mean(np.abs(fixed / Q - fp))),
                })
            rows.append({'position': scaled.position - 1,
                         'legacy_agrees': int(np.argmax(old)) == int(np.argmax(reference)),
                         'scaled_agrees': int(np.argmax(candidate)) == int(np.argmax(reference)),
                         'float_nll': float(nll(reference, target)),
                         'scaled_nll': float(nll(candidate, target)), 'layers': layer_metrics,
                         'operator_mae': {name: float(np.mean(np.abs(value / Q - floating.trace[name])))
                                          for name, value in scaled.trace.items() if name in floating.trace}})
    result = {'checkpoint_sha256': CHECKPOINT_SHA, 'split': 'calibration',
              'contract': 'scaled-q16-v2-prototype', 'positions': len(rows),
              'legacy_agreement': float(np.mean([r['legacy_agrees'] for r in rows])),
              'scaled_agreement': float(np.mean([r['scaled_agrees'] for r in rows])),
              'nll_degradation': float(np.mean([r['scaled_nll'] for r in rows]) /
                                       np.mean([r['float_nll'] for r in rows]) - 1),
              'rows': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
