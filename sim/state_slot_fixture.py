"""Whole-slot command stress with independent committed images per layer."""
from pathlib import Path
from random import Random
import sys
from compiler.codegen import emit_hardware_v1
from compiler.state_slots import StateSlot
from compiler.decoder import DecoderProgram
from compiler.isa import Instr
from sim.v2_decoder_fixture import write_fixture


def generate(prefix):
    rng = Random(1298)
    commands, memory, observations, expected = [], [], {}, {}
    current = {}
    sizes = [20, 40, 8, 20]
    slots = []
    stride = 64

    def emit(op, **fields):
        commands.append(Instr(op, op, fields))

    def read(layer, name):
        n = sizes[layer]
        emit('SEQ_READ', layer=layer, local=103, words=n)
        observations[name] = (len(memory), n)
        expected[name] = current[layer]
        emit('DMA_STORE', address=len(memory)*4, local=103, words=n)
        memory.extend([0]*n)

    for layer, n in enumerate(sizes):
        slots.append(StateSlot(layer, len(memory)*4, n, 4*stride))
        commands.extend(slots[-1].configure())
        current[layer] = [rng.getrandbits(32) for _ in range(n)]
        memory.extend(current[layer] + [0]*(2*stride-n))
    for bank in range(2):
        start = slots[3].base // 4 + bank * stride + sizes[3]
        guard = [rng.getrandbits(32) for _ in range(4)]
        memory[start:start+4] = guard
        observations[f'guard{bank}'] = (start, 4)
        expected[f'guard{bank}'] = guard
    for i in range(18):
        layer = i % 3
        n = sizes[layer]
        data = [rng.getrandbits(32) for _ in range(n)]
        emit('DMA_LOAD', address=4*len(memory), local=5, words=n)
        memory.extend(data)
        emit('SEQ_WRITE', layer=layer, local=5, words=n)
        read(layer, f'old{i}')
        if i % 2:
            emit('SEQ_COMMIT', layer=layer)
            current[layer] = data
        else:
            emit('SEQ_ROLLBACK', layer=layer)
            emit('SEQ_COMMIT', layer=layer)
        read(layer, f'new{i}')
        read((layer+1) % 3, f'other{i}')
        if i % 6 == 0:
            commands.extend(slots[0].snapshot(slots[3], 43))
            current[3] = current[0]
        if i % 6 == 3:
            commands.extend(slots[0].snapshot(slots[3]))
            current[3] = current[0]
        read(3, f'snapshot{i}')
        emit('SYNC')
    words = emit_hardware_v1(commands, head_dim=8, local_words=256)
    write_fixture(prefix, DecoderProgram(words, tuple(memory), observations, 256), expected)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
