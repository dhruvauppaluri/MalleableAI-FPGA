"""Submit one program via both AXI command front ends without a reference file."""
import sys
import time

from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder
from compiler.transport import Transport
from sim.scaled_decoder_fixture import apply_rings, reference_with_state
from sim.transport import Simulator
from tests.test_fabric_decode import _spec, synthetic_weights


def submit(device: Transport, program):
    device.load(program)
    device.execute()
    deadline = time.monotonic() + 240
    while not device.poll():
        if time.monotonic() > deadline:
            raise TimeoutError('RTL simulation deadline')
        time.sleep(.01)
    return device.collect()


def compare(direct, ring):
    spec = _spec(n_layers=2, d_model=16, d_ff=32, n_heads=4, n_kv_heads=1, head_dim=8,
                 vocab=32, seq=64, seq_block_order=[1, 0], seq_prefetch=True,
                 layer_types=['sliding_attention', 'full_attention'], sliding_window=8)
    weights = synthetic_weights(spec)
    prompt = [i % 32 for i in range(33)]
    config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
    program = compile_scaled_decoder(spec, weights, prompt, 4, config, stream_bytes=32,
                                     seq_engine=True, capture_intermediates=True, telemetry=True)
    outputs = []
    for binary, use_ring in ((direct, False), (ring, True)):
        with Simulator(binary, stall_mode=3, ring=use_ring) as device:
            result = submit(device, program)
        if len(result.cycles) != program.prefill_syncs + 4:
            raise AssertionError('unexpected SYNC count')
        if len(result.counters) != len(result.cycles):
            raise AssertionError('missing counter snapshots')
        for row in result.counters:
            if not 0 < row['busy_cycles'] <= row['cycles']:
                raise AssertionError('invalid cycle count')
        outputs.append(result)
    expected = apply_rings(reference_with_state(spec, weights, prompt, 4), program.observations, spec)
    for name in program.observations:
        reference = tuple(int(word) & 0xffffffff for word in expected[name])
        if any(output.observations[name] != reference for output in outputs):
            raise AssertionError(f'bad output {name}')
    for key in ('seq_read_beats', 'seq_write_beats', 'stream_read_beats', 'completed_commands'):
        if [row[key] for row in outputs[0].counters] != [row[key] for row in outputs[1].counters]:
            raise AssertionError(f'transport mismatch in {key}')
    print(f'PASS: direct and ring transports matched {sum(n for _, n in program.observations.values())} '
          f'words across {len(program.commands)} commands and {len(result.cycles)} SYNCs')


if __name__ == '__main__':
    compare(*sys.argv[1:])
