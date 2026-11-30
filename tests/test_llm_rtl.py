"""V2 fabric compile of a synthetic Qwen-shaped spec. Not OpenTPU ISA."""
import json
import unittest
from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from compiler.codegen import emit
from malleable.llm.records import PERSONALITIES, GenerationWorkload
from malleable.llm.backend import FabricBackend


class FabricCompileTests(unittest.TestCase):
    def test_personalities_compile_legal_fabric_schedules(self):
        spec = dict(family='qwen', n_layers=1, d_model=128, n_heads=1, n_kv_heads=1,
                    head_dim=128, d_ff=256, vocab=128, seq=128, batch=1, phase='prefill')
        for name in PERSONALITIES:
            cfg = PERSONALITIES[name].fabric_profile()
            schedule = compile_model(from_transformer_spec(spec), cfg)
            program = emit(schedule, cfg)
            self.assertEqual(schedule[0].op, 'CONFIG_UPDATE')
            self.assertEqual(schedule[-1].op, 'SYNC')
            self.assertIn('program', program)

    def test_fabric_backend_writes_program(self):
        spec = dict(family='qwen', n_layers=1, d_model=64, n_heads=4, n_kv_heads=4,
                    head_dim=16, d_ff=128, vocab=32, seq=128, batch=1, phase='prefill')
        workload = GenerationWorkload('fixture', context=128, seed=9)
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            backend = FabricBackend(spec, workload, Path(d))
            self.assertTrue((Path(d) / 'program.json').is_file())
            self.assertEqual(backend.stats_row()['validation'], 'v2-fabric-legal-schedule')
            json.loads((Path(d) / 'cost.json').read_text())


if __name__ == '__main__':
    unittest.main()
