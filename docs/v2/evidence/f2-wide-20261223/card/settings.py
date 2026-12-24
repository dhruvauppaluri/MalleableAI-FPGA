# E3: prompt batch and cache prefetch hint on the card. Qwen shape, synthetic weights, four layers.
import copy, gc, json, statistics as st, sys
from array import array
from dataclasses import replace
from compiler.f2_card import Card, PciWindows
from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder
from sim.scaled_decoder_fixture import apply_rings, reference_with_state
from tests.test_fabric_decode import _spec, synthetic_weights
from tools.f2.run_card import run_once
P, N, L = 128, 32, 4; rows = []; W = PciWindows(sys.argv[2])
base = _spec(n_layers=L, d_model=1024, head_dim=128, n_heads=16, n_kv_heads=8, d_ff=3072, vocab=32, seq=P + N)
base.update(pair_queries=True, residual_projection=True, qk_norm=True, rope_layout='half_split'); weights = synthetic_weights(base); prompt = [(1 + 6 * i) % 32 for i in range(P)]
ref = reference_with_state(base, weights, prompt, N)
with Card(W, timeout=10) as card:
    for hint in (False, True):
        for batch in (1, 2):
            spec = dict(base, seq_prefetch=hint)
            p = compile_scaled_decoder(spec, weights, prompt, N, FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv'), telemetry=True, stream_bytes=1024, seq_engine=True, prefill_batch=batch)
            want = apply_rings(copy.deepcopy(ref), p.observations, spec); want = {k: tuple(int(x) & 0xffffffff for x in want[k]) for k in p.observations}
            q = replace(p, memory=memoryview(bytes(memoryview(array('I', p.memory)).cast('B'))).cast('I')); gc.collect(); gc.freeze(); gc.disable(); first, step = [], []
            for _ in range(5):
                r = run_once(card, q, 60); assert all(want[k] == tuple(v) for k, v in r.observations.items()), 'differs'
                first.append(sum(r.cycles[:p.prefill_syncs])); step += r.cycles[p.prefill_syncs:]
            gc.enable(); rows.append(dict(hint=hint, batch=batch, prompt_cycles=st.median(first), step_cycles=st.mean(step), words=5 * sum(map(len, want.values())))); print(rows[-1], flush=True)
W.close(); json.dump(rows, open(sys.argv[1], 'w'), indent=1)
