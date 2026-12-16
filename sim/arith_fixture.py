"""Random, extreme-value fixtures for the scaled vector operations.

Each case loads random Q16 tensors into scratch, runs one scaled operation
(quantise, RMS norm, SwiGLU, attention, RoPE) and stores the result. Expected
words come from the ADR-0012 Python reference (`ScaledIntegerDecoder`).
Magnitudes sweep from tiny to full INT32, with exact rounding ties, clamped
exponentials and near-overflow products. Cases the reference rejects
(INT32 overflow) are skipped: the failure paths have their own directed test.
"""

import argparse
from pathlib import Path
import random

import numpy as np

from compiler.codegen import SEQ_FIELDS, emit_hardware_v1
from compiler.decoder import DecoderProgram, pack_i8
from compiler.isa import Instr
from compiler.scaled_integer import ScaledIntegerDecoder, divide_round
from sim.v2_decoder_fixture import write_fixture
from tests.test_fabric_decode import _spec, synthetic_weights

Q = 1 << 16
INT_MIN, INT_MAX = -(1 << 31), (1 << 31) - 1


def clamp(values):
    return [max(INT_MIN, min(INT_MAX, int(v))) for v in values]


def magnitude_vector(rng, n, bits=None):
    bits = bits if bits is not None else rng.choice([2, 8, 16, 20, 24, 28, 31])
    bound = (1 << bits) - 1
    return clamp(rng.randint(-bound, bound) for _ in range(n))


class Builder:
    def __init__(self, head_dim, seed, seq_engine=False):
        self.rng = random.Random(seed)
        self.seq_engine = seq_engine
        self.head_dim = head_dim
        spec = _spec(n_layers=1, d_model=2 * head_dim, n_heads=2, n_kv_heads=1,
                     head_dim=head_dim, d_ff=32, vocab=32, seq=64)
        self.model = ScaledIntegerDecoder(spec, synthetic_weights(spec))
        self.memory = []
        self.schedule = []
        self.observations = {}
        self.expected = {}
        self.work = 4100                      # scratch above the exponential table
        self.high = self.work + 1000          # scratch high-water mark
        self.table = 0
        self.cases = 0
        address = self.external(self.model.exponential.tolist())
        self.schedule.append(Instr('DMA_LOAD', 'table', dict(address=address, local=self.table, words=4097)))

    def external(self, words):
        address = len(self.memory) * 4
        self.memory.extend(int(w) & 0xffffffff for w in words)
        return address

    def load(self, name, words, base):
        self.schedule.append(Instr('DMA_LOAD', name, dict(address=self.external(words), local=base,
                                                          words=len(words))))

    def observe(self, name, base, values):
        address = self.external([0] * len(values))
        self.schedule.append(Instr('DMA_STORE', name, dict(address=address, local=base, words=len(values))))
        self.observations[name] = (address // 4, len(values))
        self.expected[name] = [int(v) for v in values]

    def op(self, op, name, **fields):
        self.schedule.append(Instr('VECTOR_OP', name, dict(op=op, **fields)))

    def end_case(self):
        self.cases += 1
        self.schedule.append(Instr('SYNC', f'case{self.cases}', {}))

    # ----- cases -----
    def quantize(self):
        rng = self.rng
        n = rng.randint(1, 64)
        if rng.random() < 0.5:
            step = rng.choice([1, 2, 3, 127, 128, 255, 1000, rng.randint(1, 1 << 24)])
            values = [rng.randint(-127 * step, 127 * step) for _ in range(n)]
            values[rng.randrange(n)] = rng.choice([-1, 1]) * 127 * step    # pin the step
            if step % 2 == 0:                                           # exact ties
                for i in range(min(n, 4)):
                    values[rng.randrange(n)] = (2 * rng.randint(-63, 63) + 1) * (step // 2)
            values = clamp(values)
        elif rng.random() < 0.5:
            # The step is ceil(max / 127) = (max + 126) // 127. Land the maximum on the
            # residues where a mistyped reciprocal constant changes the answer.
            k = rng.choice([1, 2, 3, rng.randint(1, 1 << 24), (INT_MAX - 2) // 127])
            peak = min(INT_MAX, 127 * k + rng.choice([0, 1, 2, 125, 126]))
            values = [rng.randint(-peak, peak) for _ in range(n)]
            values[rng.randrange(n)] = rng.choice([-1, 1]) * peak
        else:
            values = magnitude_vector(rng, n)
            if rng.random() < 0.3:
                values[rng.randrange(n)] = rng.choice([INT_MIN, INT_MAX])
        step = max(1, (max(abs(v) for v in values) + 126) // 127)
        packed = divide_round(np.asarray(values, dtype=object), step)
        words = pack_i8([int(v) for v in packed])
        base = self.work
        self.load(f'q{self.cases}.in', [v & 0xffffffff for v in values], base)
        out, step_at = base + 80, base + 70
        self.op('scaled_quantize', f'q{self.cases}', source=base, output=out, count=n, auxiliary=step_at)
        self.observe(f'q{self.cases}.packed', out, words)
        self.observe(f'q{self.cases}.step', step_at, [step])
        self.end_case()

    def rmsnorm(self):
        rng = self.rng
        n = rng.randint(1, 64)
        values = magnitude_vector(rng, n, rng.choice([8, 16, 20, 24, 26]))
        gains = [rng.choice([rng.randint(-4 * Q, 4 * Q), Q, rng.randint(1, 1 << 24)]) for _ in range(n)]
        epsilon = rng.choice([0, 1, 65, rng.randint(0, 1 << 24), rng.randint(0, (1 << 32) - 1)])
        self.model.constants['arith.gain'] = np.asarray(gains, dtype=np.int64)
        self.model.epsilon = epsilon
        try:
            expected = self.model.norm(np.asarray(values, dtype=np.int64), 'arith.gain')
        except OverflowError:
            return False
        base = self.work
        self.load(f'n{self.cases}.in', [v & 0xffffffff for v in values], base)
        self.load(f'n{self.cases}.gain', [g & 0xffffffff for g in gains], base + 70)
        self.load(f'n{self.cases}.eps', [epsilon], base + 140)
        self.op('scaled_rmsnorm', f'n{self.cases}', source=base, output=base + 150, count=n,
                auxiliary=base + 70, extra=base + 140)
        self.observe(f'n{self.cases}.out', base + 150, [int(v) for v in expected])
        self.end_case()
        return True

    def swiglu(self):
        rng = self.rng
        n = rng.randint(1, 64)
        gate = [rng.choice([rng.randint(-300, 300), rng.randint(-5 * Q, 5 * Q),
                            rng.randint(-40 * Q, 40 * Q), rng.randint(INT_MIN, INT_MAX)])
                for _ in range(n)]
        up = magnitude_vector(rng, n, rng.choice([8, 16, 20, 24]))
        try:
            expected = self.model.swiglu(np.asarray(gate, dtype=np.int64), np.asarray(up, dtype=np.int64))
        except OverflowError:
            return False
        base = self.work
        self.load(f's{self.cases}.gate', [v & 0xffffffff for v in gate], base)
        self.load(f's{self.cases}.up', [v & 0xffffffff for v in up], base + 70)
        self.op('scaled_swiglu', f's{self.cases}', source=base, output=base + 140, count=n,
                auxiliary=base + 70, extra=self.table)
        self.observe(f's{self.cases}.out', base + 140, [int(v) for v in expected])
        self.end_case()
        return True

    def attention_long(self):
        """Hundreds to over a thousand keys: exercises the score buffer."""
        choices = [100, 300, 777, 1200, 2049]
        if self.seq_engine:
            choices += [4095, 4096]                      # the score buffer's full extent
        return self.attention(self.rng.choice(choices))

    def attention_window(self):
        """Sliding window: a ring of 2^k slots holding the last positions."""
        log2_window = self.rng.choice([2, 3, 5, 7])
        total = self.rng.randint(1, 3 * (1 << log2_window) + 5)
        return self.attention(total, log2_window)

    def attention(self, n=None, log2_window=None):
        rng = self.rng
        hd = self.head_dim
        if n is None:
            n = rng.randint(1, 40)
        total = n
        if log2_window is not None:
            n = min(total, 1 << log2_window)
        bits = rng.choice([4, 10, 14, 16, 20, 26])
        query = magnitude_vector(rng, hd, bits)
        keys = [magnitude_vector(rng, hd, bits) for _ in range(n)]
        values = [magnitude_vector(rng, hd, rng.choice([8, 16, 24, 31])) for _ in range(n)]
        try:
            expected = self.model.attention(np.asarray(query, dtype=np.int64),
                                            np.asarray(keys, dtype=np.int64),
                                            np.asarray(values, dtype=np.int64))
        except OverflowError:
            return False
        base = self.work
        if self.seq_engine:
            return self.seq_attention(query, keys, values, expected, total, log2_window)
        keys_at, values_at = base + hd + 16, base + hd + 16 + n * hd
        out_at = values_at + n * hd
        self.high = max(self.high, out_at + hd + 64)
        self.load(f'a{self.cases}.q', [v & 0xffffffff for v in query], base)
        self.load(f'a{self.cases}.k', [v & 0xffffffff for k in keys for v in k], keys_at)
        self.load(f'a{self.cases}.v', [v & 0xffffffff for k in values for v in k], values_at)
        self.schedule.append(Instr('ATTENTION', f'a{self.cases}', dict(
            op='scaled_attention', source=base, output=out_at, count=n,
            auxiliary=keys_at, extra=values_at, table=self.table)))
        self.observe(f'a{self.cases}.out', out_at, [int(v) for v in expected])
        self.end_case()
        return True

    def seq_attention(self, query, keys, values, expected, total, log2_window):
        """Keys and values live in external memory; SEQ_ATTEND streams them.

        FULL: entry p at slot p. WINDOW: the last n of `total` positions in a
        ring of 2^log2_window slots, so the stream wraps when the oldest kept
        position's slot is past the newest one's. Regions start at random word
        offsets so beats are unaligned.
        """
        hd = self.head_dim
        n = len(keys)
        window = 1 << log2_window if log2_window is not None else None
        slots = window if window else n
        def region(entries):
            ring = [[0] * hd for _ in range(slots)]
            first = total - n
            for i, entry in enumerate(entries):
                position = first + i
                ring[position % slots if window else position] = entry
            self.memory.extend([0] * self.rng.randint(0, 7))     # unaligned start
            return self.external([v & 0xffffffff for e in ring for v in e])
        key_base, value_base = region(keys), region(values)
        fields = {'key_base': key_base, 'value_base': value_base, 'head_stride': 4 * slots * hd,
                  'geometry': 1 | (hd << 8) | ((1 if window else 0) << 16)
                              | ((log2_window or 0) << 24),
                  'capacity': slots}          # WINDOW: the window, here the whole ring
        for name, value in fields.items():
            self.schedule.append(Instr('SEQ_CFG', f'a{self.cases}.{name}', dict(
                layer=0, field=SEQ_FIELDS[name], value=value)))
        base = self.work
        out_at = base + hd + 16
        self.high = max(self.high, out_at + hd + 64)
        self.load(f'a{self.cases}.q', [v & 0xffffffff for v in query], base)
        self.schedule.append(Instr('SEQ_ATTEND', f'a{self.cases}', dict(
            layer=0, head=0, query=base, output=out_at, table=self.table, positions=total)))
        self.observe(f'a{self.cases}.out', out_at, [int(v) for v in expected])
        self.end_case()
        return True

    def rope(self):
        rng = self.rng
        hd = self.head_dim
        n = hd * rng.randint(1, 4)
        position = rng.randrange(64)
        values = magnitude_vector(rng, n, rng.choice([8, 16, 24, 30]))
        self.model.position = position
        try:
            expected = self.model.rope(np.asarray(values, dtype=np.int64))
        except OverflowError:
            return False
        coefficients = [*self.model.cosine[position], *self.model.sine[position]]
        base = self.work
        span = max(70, n + 8)                 # wide heads: keep input, tables and output apart
        self.high = max(self.high, base + 3 * span + 64)
        self.load(f'r{self.cases}.in', [v & 0xffffffff for v in values], base)
        self.load(f'r{self.cases}.cs', [int(c) & 0xffffffff for c in coefficients], base + span)
        self.op('scaled_rope', f'r{self.cases}', source=base, output=base + 2 * span, count=n,
                auxiliary=base + span)
        self.observe(f'r{self.cases}.out', base + 2 * span, [int(v) for v in expected])
        self.end_case()
        return True

    def residual(self):
        rng = self.rng
        n = rng.randint(1, 64)
        a = magnitude_vector(rng, n, rng.choice([8, 16, 24, 30]))
        b = magnitude_vector(rng, n, rng.choice([8, 16, 24, 30]))
        total = [x + y for x, y in zip(a, b)]
        if any(not INT_MIN <= t <= INT_MAX for t in total):
            return False
        base = self.work
        self.load(f'e{self.cases}.a', [v & 0xffffffff for v in a], base)
        self.load(f'e{self.cases}.b', [v & 0xffffffff for v in b], base + 70)
        self.op('scaled_residual', f'e{self.cases}', source=base, output=base + 140, count=n,
                auxiliary=base + 70)
        self.observe(f'e{self.cases}.out', base + 140, total)
        self.end_case()
        return True


def build(prefix, head_dim, cases, seed, long_attention=False, seq_engine=False):
    builder = Builder(head_dim, seed, seq_engine)
    makers = [builder.quantize, builder.rmsnorm, builder.swiglu, builder.attention,
              builder.rope, builder.residual]
    if seq_engine:
        makers.append(builder.attention_window)
    if long_attention:
        makers.append(builder.attention_long)
    done = {m.__name__: 0 for m in makers}
    while builder.cases < cases:
        maker = makers[builder.cases % len(makers)]
        if maker() is not False:
            done[maker.__name__] += 1
    scratch = builder.high
    commands = emit_hardware_v1(builder.schedule, lanes=16, matrix_columns=8,
                                local_words=scratch, head_dim=head_dim)
    program = DecoderProgram(commands, tuple(builder.memory), builder.observations, scratch)
    write_fixture(Path(prefix), program, builder.expected)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--head-dim', type=int, choices=(4, 8, 16, 32, 64, 128), default=8)
    parser.add_argument('--cases', type=int, default=240)
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--long-attention', action='store_true',
                        help='add attention cases with hundreds to thousands of keys (large simulators only)')
    parser.add_argument('--seq-engine', action='store_true',
                        help='attention cases read keys and values through SEQ_ATTEND, '
                             'including sliding-window rings')
    args = parser.parse_args()
    done = build(args.prefix, args.head_dim, args.cases, args.seed, args.long_attention,
                 args.seq_engine)
    print('cases:', done)


if __name__ == '__main__':
    main()
