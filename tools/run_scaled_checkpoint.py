"""Generate continuation tokens with the scaled Stories260K RTL simulator."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder
from sim.scaled_decoder_fixture import reference
from sim.v2_decoder_fixture import write_fixture
from sim.validate_v2_checkpoint import TOKENIZER_SHA, load_checkpoint


COUNTERS = re.compile(
    r'^TOKEN step=(\d+) cycles=(\d+) read_bytes=(\d+) write_bytes=(\d+) '
    r'overlap=(\d+) axi_stalls=(\d+) conflict=(\d+)$', re.MULTILINE
)
PASS = re.compile(r'^PASS: RTL decoder verified (\d+) tokens and (\d+) reference words$',
                  re.MULTILINE)
COUNTER_NAMES = ('position', 'cycles', 'read_bytes', 'write_bytes',
                 'overlap_cycles', 'axi_stall_cycles', 'prefetch_conflict_cycles')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_memory(path, words):
    """Read the exact initialized span written by SystemVerilog $writememh."""
    field_pattern = re.compile(r'[0-9a-fA-F]{1,8}')
    memory = []
    for line in path.read_text(encoding='ascii').splitlines():
        for field in line.split('//', 1)[0].split():
            if field.startswith('@'):
                if int(field[1:], 16) != len(memory):
                    raise ValueError('unexpected address in simulator memory dump')
            elif field_pattern.fullmatch(field):
                memory.append(int(field, 16))
            else:
                raise ValueError(f'invalid word in simulator memory dump: {field!r}')
    if len(memory) != words:
        raise ValueError(f'simulator memory dump contains {len(memory)} words, expected {words}')
    return memory


def run(args):
    import sentencepiece

    checkpoint, tokenizer_path, simulator = (
        path.resolve() for path in (args.checkpoint, args.tokenizer, args.simulator)
    )
    tokenizer_sha = sha256(tokenizer_path)
    if tokenizer_sha != TOKENIZER_SHA:
        raise ValueError('expected the pinned Stories260K tokenizer')
    spec, weights = load_checkpoint(checkpoint)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
    prompt = (tokenizer.encode(args.prompt, add_bos=True) if args.prompt is not None else
              [int(token) for token in args.prompt_ids.split(',')])
    if not prompt or any(token < 0 or token >= spec['vocab'] for token in prompt):
        raise ValueError('prompt must contain valid checkpoint token IDs')
    if args.max_new < 1:
        raise ValueError('--max-new must be at least one')
    # The last prompt token produces the first continuation token.
    steps = len(prompt) + args.max_new - 1
    if steps > spec['seq']:
        raise ValueError(f'prompt and generation require {steps} positions, limit is {spec["seq"]}')

    config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
    program = compile_scaled_decoder(spec, weights, prompt, args.max_new - 1, config,
                                     capture_intermediates=args.capture_intermediates)
    checked_words = sum(size for _, size in program.observations.values())
    for name, actual, limit in (
        ('commands', len(program.commands), 8192),
        ('AXI words', len(program.memory), 262144),
        ('checked words', checked_words, 65536),
        ('scratch words', program.scratch_words, 65536),
    ):
        if actual > limit:
            raise ValueError(f'fixture requires {actual} {name}, simulator target capacity is {limit}')

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('artifact directory must be empty')
    expected = reference(spec, weights, prompt, args.max_new - 1)
    fixture = output / 'decoder'
    write_fixture(fixture, program, expected)
    dump, log = output / 'result.hex', output / 'simulator.log'
    command = [str(simulator), f'+decoder={fixture}', f'+stall_mode={args.stall_mode}',
               f'+result={dump}']
    with log.open('wb') as log_file:
        completed = subprocess.run(command, cwd=output, stdout=log_file,
                                   stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise ValueError(f'simulator exited with status {completed.returncode}. See {log}')
    transcript = log.read_text(encoding='utf-8')
    counts = [tuple(map(int, pair)) for pair in PASS.findall(transcript)]
    if counts != [(steps, checked_words)]:
        raise ValueError(f'simulator did not report the expected verification result. See {log}')
    counters = [dict(zip(COUNTER_NAMES, map(int, row))) for row in COUNTERS.findall(transcript)]
    if [record['position'] for record in counters] != list(range(steps)):
        raise ValueError(f'simulator did not report counters for every position. See {log}')
    if not dump.is_file():
        raise ValueError(f'simulator did not write its result memory. See {log}')

    words = read_memory(dump, len(program.memory))
    for name, (base, size) in program.observations.items():
        if words[base:base + size] != [value & 0xffffffff for value in expected[name]]:
            raise ValueError(f'RTL result memory differs from the reference at {name!r}')
    generated = [words[program.observations[f't{position}.token'][0]]
                 for position in range(len(prompt) - 1, steps)]
    if any(token >= spec['vocab'] for token in generated):
        raise ValueError('simulator emitted a token ID outside the vocabulary')

    artifacts = [fixture.with_suffix(suffix) for suffix in ('.commands', '.memory', '.checks', '.sizes')]
    result = {
        'execution': 'rtl-simulation',
        'numeric_contract': 'scaled-q16-v2-prototype',
        'checkpoint_sha256': sha256(checkpoint),
        'tokenizer_sha256': tokenizer_sha,
        'simulator_sha256': sha256(simulator),
        'simulator_command': command,
        'prompt_ids': prompt,
        'generated_ids': generated,
        'generated_text': tokenizer.decode(generated),
        'verified_words': checked_words,
        'positions': counters,
        'totals': {name: sum(record[name] for record in counters) for name in COUNTER_NAMES[1:]},
        'sha256': {path.name: sha256(path) for path in [*artifacts, dump, log]},
    }
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument('--prompt', help='text input, with a beginning-of-sequence token prepended')
    prompt.add_argument('--prompt-ids', help='comma-separated token IDs supplied exactly as given')
    parser.add_argument('--max-new', type=int, default=1, help='number of continuation tokens')
    parser.add_argument('--simulator', type=Path, required=True, help='built Vv2_axi_top_tb executable')
    parser.add_argument('--output', type=Path, required=True, help='empty artifact directory')
    parser.add_argument('--stall-mode', type=int, choices=range(4), default=0)
    parser.add_argument('--capture-intermediates', action='store_true',
                        help='also compare intermediate tensors and logits')
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
