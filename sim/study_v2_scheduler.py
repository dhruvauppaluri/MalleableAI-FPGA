"""Evaluate temporal predictors on exact matched Icarus decoder replays."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from optimizer.features import decoder_decision_features, decoder_observation
from optimizer.temporal import choose_columns, fit_trace_model
from sim.benchmark_v2_decoder import run_case


def groups(rows):
    grouped = defaultdict(dict)
    for run in rows:
        key = tuple(run[k] for k in ('width', 'kv_heads', 'prompt_length', 'stall_mode',
                                    'weight_seed', 'memory_seed'))
        grouped[key][run['columns']] = run
    return grouped


def training_sequence(runs):
    baseline = runs[max(runs)]
    for step, _ in enumerate(baseline['tokens']):
        previous = baseline['tokens'][step - 1] if step else None
        yield decoder_observation(previous), [
            (decoder_decision_features(run, step, columns), run['tokens'][step]['cycles'])
            for columns, run in sorted(runs.items())
        ]


def evaluate(predictor, test, *, fixed=False):
    errors, regrets, decisions, overhead, drift = [], [], [], [], []
    correct = 0
    for key, runs in test.items():
        baseline = runs[max(runs)]
        current = max(runs)
        state = predictor.state(fixed=fixed)
        floating = predictor.state()
        previous = None
        schedule = []
        for step, _ in enumerate(baseline['tokens']):
            features = {column: decoder_decision_features(run, step, column)
                        for column, run in runs.items()}
            times = {column: run['tokens'][step]['cycles'] for column, run in runs.items()}
            obs = decoder_observation(previous)
            start = time.perf_counter_ns()
            state.observe(obs)
            current = choose_columns(predictor, state, features, current)
            overhead.append(time.perf_counter_ns() - start)
            prediction = {col: predictor.predict(state, x) for col, x in features.items()}
            errors.extend(abs(prediction[col] - times[col]) for col in times)
            regrets.append(times[current] - min(times.values()))
            correct += times[current] == min(times.values())
            schedule.append(current)
            previous = runs[current]['tokens'][step]
            if fixed:
                floating.observe(obs)
                drift.append(float(np.max(np.abs(state.hidden - floating.hidden))))
        decisions.append((key, schedule))
    return {
        'mae_cycles': float(np.mean(errors)), 'p95_error_cycles': float(np.quantile(errors, 0.95)),
        'ranking_accuracy': correct / len(regrets), 'mean_regret_cycles': float(np.mean(regrets)),
        'total_predicted_policy_cycles': sum(
            test[key][col]['tokens'][step]['cycles']
            for key, schedule in decisions for step, col in enumerate(schedule)
        ),
        'median_host_decision_ns': int(np.median(overhead)),
        'max_state_drift': max(drift, default=0), 'decisions': decisions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('build/v2_scheduler_results.json'))
    parser.add_argument('--executable', type=Path, default=Path('build/v2_decoder_tb.out'))
    parser.add_argument('--vvp', default='vvp')
    args = parser.parse_args()
    benchmark = json.loads(args.input.read_text(encoding='utf-8'))
    data = groups(benchmark['cases'])
    train = [list(training_sequence(runs)) for key, runs in data.items()
             if key[0] < 16 and key[3] in (1, 2)]
    test = {key: runs for key, runs in data.items() if key[0] == 16 and key[3] == 3}
    if not train or not test or any(set(runs) != {2, 4, 8} for runs in data.values()):
        raise ValueError('scheduler study requires complete, disjoint replay groups')
    results = {}
    for kind in ('analytical', 'linear', 'mlp', 'history_mlp', 'gru', 'ssm'):
        predictor = fit_trace_model(kind, train)
        results[kind] = evaluate(predictor, test)
        if kind == 'ssm':
            results['ssm_q10'] = evaluate(predictor, test, fixed=True)
            results['ssm_q10']['decay'] = predictor.decay
    fixed = {
        columns: sum(sum(t['cycles'] for t in group[columns]['tokens']) for group in test.values())
        for columns in (2, 4, 8)
    }
    held_in = {columns: sum(sum(t['cycles'] for t in runs[columns]['tokens'])
                           for key, runs in data.items() if key[0] < 16 and key[3] in (1, 2))
               for columns in (2, 4, 8)}
    autotuned = min(held_in, key=held_in.get)
    oracle = sum(min(run['tokens'][step]['cycles'] for run in runs.values())
                 for runs in test.values() for step in range(len(runs[8]['tokens'])))
    output_dir = args.output.parent / 'v2_policy_replay'
    output_dir.mkdir(parents=True, exist_ok=True)

    def replay_policy(name, decisions):
        runs = []
        for key, schedule in decisions:
            width, kv_heads, prompt_length, stall_mode, weight_seed, memory_seed = key
            runs.append(run_case(
                args.executable, output_dir, label=f'{name}-{weight_seed}', width=width,
                kv_heads=kv_heads, prompt_length=prompt_length, decode_steps=4,
                columns=8, lanes=16, weight_seed=weight_seed, memory_seed=memory_seed,
                stall_mode=stall_mode, weight_policy='prefetch', vvp=args.vvp,
                column_schedule=schedule,
            ))
        return runs

    feedback = []
    for key, runs in test.items():
        column = 8
        schedule = []
        for step in range(len(runs[8]['tokens'])):
            schedule.append(column)
            trace = runs[column]['tokens'][step]
            column = 4 if trace['axi_stalls'] / trace['cycles'] > 0.5 else 8
        feedback.append((key, schedule))

    ssm_replay = replay_policy('ssm', results['ssm_q10']['decisions'])
    threshold_replay = replay_policy('threshold', feedback)

    report = {
        'source_commit': benchmark['source_commit'], 'training_groups': len(train),
        'evaluation_groups': len(test), 'fixed_cycles': fixed, 'oracle_cycles': oracle,
        'autotuned_columns': autotuned, 'autotuned_cycles': fixed[autotuned],
        'models': results, 'ssm_policy_cycles': sum(r['ttft_cycles'] + r['decode_cycles'] for r in ssm_replay),
        'ssm_policy_replays': ssm_replay,
        'threshold_policy_cycles': sum(r['ttft_cycles'] + r['decode_cycles'] for r in threshold_replay),
        'threshold_policy_replays': threshold_replay,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items()
                      if key != 'models' and not key.endswith('_replays')}, indent=2))


if __name__ == '__main__':
    main()
