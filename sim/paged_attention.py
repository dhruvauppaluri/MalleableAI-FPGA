"""Exercise the product command stream against independent dense histories."""
from pathlib import Path
import random
import sys

import numpy as np

from compiler.codegen import SEQ_FIELDS, emit_hardware_v1, seq_geometry
from compiler.decoder import DecoderProgram
from compiler.isa import Instr
from compiler.sequence_migration import KVLayer, SequenceImage
from sim.arith_fixture import Builder
from sim.scaled_decoder_fixture import make_fixture
from tests.test_fabric_decode import _spec, synthetic_weights
from sim.v2_decoder_fixture import write_fixture


def generate(prefix, fork=False, migrate=False, *, seed=None):
    b = Builder(8, 127, seq_engine=True)
    order = [5, 1, 3, 0, 4, 2]
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(order)
    pages = {1: order[:3], 2: order[3:]}
    stride = 6 * 32 * 8
    regions = {}
    history = {}
    images = {}

    def emit(op, **fields):
        b.schedule.append(Instr(op, op, fields))

    if migrate:
        b.external([0] * (-len(b.memory) % 8))
    for layer, window in enumerate((None, 45, 6)):
        # Two heads, two passes, unaligned regions with distinct canaries.
        for kind in ('key_base', 'value_base'):
            images[layer, kind] = [0x5a123456] * (2 * stride)
            regions[layer, kind] = b.external(images[layer, kind])
        ring = (window - 1).bit_length() if window else 0
        for field, value in dict(key_base=regions[layer, 'key_base'],
                                 value_base=regions[layer, 'value_base'],
                                 head_stride=stride * 4, capacity=window or 96,
                                 geometry=seq_geometry(2, 8, int(bool(window)), ring)).items():
            emit('SEQ_CFG', layer=layer, field=SEQ_FIELDS[field], value=value)
    for block in order:
        emit('SEQ_SEED', block=block)
    for sid in ([1] if migrate else pages):
        emit('SEQ_OPEN', sequence=sid, blocks=3)

    def step(sid, pos, epoch):
        for layer, window in enumerate((None, 45, 6)):
            key, val = [[b.rng.randint(-50000, 50000) for _ in range(16)] for _ in range(2)]
            if not pos:
                history[sid, layer] = []
            history[sid, layer].append((key, val))
            slot = pos % (1 << (window - 1).bit_length()) if window else pos
            physical = pages[sid][slot // 32] * 32 + slot % 32
            for kind, vector in (('key_base', key), ('value_base', val)):
                for head in range(2):
                    start = head * stride + physical * 8
                    images[layer, kind][start:start+8] = vector[head*8:head*8+8]
            b.load('kv', key+val, b.work)
            emit('SEQ_APPEND', sequence=sid, layer=layer, position=pos,
                 key=b.work, value=b.work+16, words=16)
            if pos not in (0, 7, 8, 31, 32, 44, 45, 62, 63, 64, 65, 71):
                continue
            entries = history[sid, layer][-(window or 96):]
            for head in range(2):
                q = np.array([b.rng.randint(-12000, 12000) for _ in range(16)], dtype=np.int64)
                kv = np.array(entries, dtype=np.int64)[:, :, 8*head:8*head+8]
                out = np.concatenate([b.model.attention(query, kv[:, 0], kv[:, 1])
                                      for query in q.reshape(2, 8)])
                b.load('q', q, b.work+33)
                emit('SEQ_ATTEND', sequence=sid, layer=layer, positions=pos+1, pair=1,
                     head=head, query=b.work+33, output=b.work+51, table=b.table)
                b.observe(f'{epoch}.{sid}.{layer}.{pos}.{head}', b.work+51, out)
        b.end_case()

    if migrate:
        for pos in range(65):
            step(1, pos, 0)
        layers = (KVLayer(0, 2, 8, 96), KVLayer(1, 2, 8, 45, 64), KVLayer(2, 2, 8, 6, 8))
        layout = SequenceImage(64 << 30, 65, layers)
        b.schedule.extend(layout.spill(1))
        # Derive image addresses independently from the dense oracle.
        ddr_word = 131072
        for layer, ring in enumerate((96, 64, 8)):
            history[2, layer] = history[1, layer].copy()
            image = [x for kv in history[1, layer][-ring:] for head in range(2)
                     for vector in kv for x in vector[head*8:head*8+8]]
            name = f'ddr{layer}'
            b.observations[name] = (ddr_word, len(image))
            ddr_word += len(image)
            b.expected[name] = image
        emit('SEQ_CLOSE', sequence=1)
        emit('SEQ_OPEN', sequence=2, blocks=layout.blocks)
        emit('SEQ_OPEN', sequence=1, blocks=3)
        for pos in range(65):
            step(1, pos, 1)
        b.schedule.extend(layout.restore(2, layers=layers))
        for layer, ring in enumerate((96, 64, 8)):
            for pos in range(max(0, 65-ring), 65):
                slot = pos % ring
                physical = pages[2][slot // 32] * 32 + slot % 32
                for kind, vector in zip(('key_base', 'value_base'), history[2, layer][pos]):
                    for head in range(2):
                        start = head * stride + physical * 8
                        images[layer, kind][start:start+8] = vector[head*8:head*8+8]
        for pos in range(65, 72):
            step(2, pos, 2)
        for sid in (1, 2):
            emit('SEQ_CLOSE', sequence=sid)
    elif seed is not None:
        # Reassign both page lists to the opposite owners after each epoch.
        # The independent dense histories reset only on the new owner's first append.
        for epoch, lengths in enumerate(((66, 47), (33, 67), (10, 34))):
            remaining = [sid for sid, count in enumerate(lengths, 1) for _ in range(count)]
            rng.shuffle(remaining)
            positions = {1: 0, 2: 0}
            for sid in remaining:
                step(sid, positions[sid], epoch)
                positions[sid] += 1
            closing = rng.sample([1, 2], 2)
            for sid in closing:
                emit('SEQ_CLOSE', sequence=sid)
            if epoch < 2:
                pages[1], pages[2] = pages[2], pages[1]
                for sid in reversed(closing):
                    emit('SEQ_OPEN', sequence=sid, blocks=3)
    elif fork:
        for pos in range(44):
            step(1, pos, 0)
        for layer in range(3):
            emit('SEQ_COPY', source=1, sequence=2, layer=layer, positions=44)
            history[2, layer] = history[1, layer].copy()
        for pos in range(44, 72):
            step(2, pos, 0)
        emit('SEQ_CLOSE', sequence=2)
        for pos in range(44, 72):
            step(1, pos, 0)
        emit('SEQ_CLOSE', sequence=1)
    else:
        for pos in range(72):
            for sid in (1, 2):
                step(sid, pos, 0)
        emit('SEQ_CLOSE', sequence=1)
        emit('SEQ_OPEN', sequence=1, blocks=3)
        for pos in range(9):
            step(1, pos, 1)
        for sid in (2, 1):
            emit('SEQ_CLOSE', sequence=sid)
    for region, data in images.items():
        name = str(region)
        b.observations[name] = (regions[region] // 4, len(data))
        b.expected[name] = data
    words = emit_hardware_v1(b.schedule, head_dim=8, local_words=b.high)
    write_fixture(prefix, DecoderProgram(words, tuple(b.memory), b.observations, b.high), b.expected)


def decoder(prefix, hints=False):
    spec = _spec(n_layers=2, d_model=16, d_ff=32, n_heads=2, n_kv_heads=1,
                 head_dim=8, vocab=32, seq=80, seq_prefetch=hints, seq_block_order=[3, 0, 2],
                 layer_types=['sliding_attention', 'full_attention'], sliding_window=16)
    return make_fixture(prefix, spec, synthetic_weights(spec), [i % 32 for i in range(64)], 5,
                        stream_bytes=32, seq_engine=True, capture_intermediates=False)


if __name__ == '__main__':
    path = Path(sys.argv[1])
    generate(path)
    generate(path.with_name(path.name + "_reuse"), seed=20261217)
    generate(path.with_name(path.name + "_fork"), fork=True)
    decoder(path.with_name(path.name + '_decoder'))
    decoder(path.with_name(path.name + '_hints'), hints=True)
