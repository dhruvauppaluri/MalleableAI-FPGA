"""Speculative paged attention against separate committed and tentative lists."""
from pathlib import Path
import sys

import numpy as np

from compiler.codegen import SEQ_FIELDS, emit_hardware_v1, seq_geometry
from compiler.decoder import DecoderProgram
from compiler.isa import Instr
from sim.arith_fixture import Builder
from sim.v2_decoder_fixture import write_fixture


def generate(prefix):
    b = Builder(8, 644, seq_engine=True)
    histories = {}
    blocks = {1: [3, 1], 2: [0, 2]}
    image = {}
    base = {}
    stride = 128 * 8
    serial = 0

    def issue(op, **meta):
        b.schedule.append(Instr(op, op, meta))

    for layer, window in enumerate((None, 6, 36)):
        for kind in range(2):
            image[layer, kind] = [0x2aac4752] * (2 * stride)
            base[layer, kind] = b.external(image[layer, kind])
        for field, value in dict(key_base=base[layer, 0], value_base=base[layer, 1],
                                 head_stride=4*stride, capacity=window or 64,
                                 geometry=seq_geometry(2, 8, int(bool(window)),
                                                       (window-1).bit_length() if window else 0)).items():
            issue('SEQ_CFG', layer=layer, field=SEQ_FIELDS[field], value=value)
    for ids in blocks.values():
        for block in ids:
            issue('SEQ_SEED', block=block)
    for sid in blocks:
        issue('SEQ_OPEN', sequence=sid, blocks=2)

    def append(sid, tentative):
        entries = histories.setdefault((sid, layer), [])
        pair = [[b.rng.randint(-50000, 50000) for _ in range(16)] for _ in range(2)]
        b.load('kv', pair[0]+pair[1], b.work)
        issue('SEQ_APPEND', layer=layer, position=len(entries), sequence=sid,
              key=b.work, value=b.work+16, words=16, speculative=int(tentative))
        entries.append(pair)

    def attend(sid):
        nonlocal serial
        entries = histories[sid, layer]
        history = np.array(entries[-(window or 64):], dtype=np.int64)
        for head in range(2):
            q = np.array([b.rng.randint(-16000, 16000) for _ in range(16)], dtype=np.int64)
            kv = history[:, :, head*8:head*8+8]
            result = np.concatenate([b.model.attention(row, kv[:, 0], kv[:, 1])
                                     for row in q.reshape(2, 8)])
            b.load('q', q, b.work+33)
            issue('SEQ_ATTEND', layer=layer, sequence=sid, positions=len(entries), head=head,
                  pair=1, query=b.work+33, output=b.work+51, table=b.table)
            b.observe(f'attend{serial}', b.work+51, result)
            serial += 1
        b.end_case()

    for layer, window in enumerate((None, 6, 36)):
        # All-tail reads, then a commit with no previous physical history.
        for _ in range(3):
            append(1, True)
        attend(1)
        issue('SEQ_COMMIT', layer=layer, sequence=1)
        attend(1)
        for _ in range(27):
            append(1, False)
        append(2, False)
        # Cross position 32 twice, first with rejected drafts. The other
        # owner can still publish and attend while this layer is drafting.
        for accept, count in ((False, 8), (True, 8), (False, 1), (True, 5)):
            attend(1)
            for _ in range(count):
                append(1, True)
                attend(1)
            append(2, False)
            attend(2)
            issue('SEQ_COMMIT' if accept else 'SEQ_ROLLBACK', layer=layer, sequence=1)
            if not accept:
                del histories[1, layer][-count:]
            attend(1)
        # Reuse the workspace for the other owner and leave no physical
        # writes from its rolled-back draft, including a wrap at slot 8.
        for _ in range(8):
            append(2, True)
        attend(2)
        issue('SEQ_ROLLBACK', layer=layer, sequence=2)
        del histories[2, layer][-8:]
        attend(2)
        for sid, pages in blocks.items():
            for pos, pair in enumerate(histories[sid, layer]):
                slot = pos % (1 << (window-1).bit_length()) if window else pos
                physical = pages[slot // 32]*32 + slot % 32
                for kind in range(2):
                    for head in range(2):
                        offset = stride*head + physical*8
                        image[layer, kind][offset:offset+8] = pair[kind][8*head:8*head+8]
    for sid in blocks:
        issue('SEQ_CLOSE', sequence=sid)
    b.end_case()
    for key, values in image.items():
        b.observations[str(key)] = (base[key]//4, len(values))
        b.expected[str(key)] = values
    words = emit_hardware_v1(b.schedule, local_words=b.high, head_dim=8)
    write_fixture(prefix, DecoderProgram(words, tuple(b.memory), b.observations, b.high), b.expected)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
