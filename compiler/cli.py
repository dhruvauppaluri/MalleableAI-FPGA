import json
from .frontend import from_transformer_spec
from .scheduling import compile_model
from .cost_model import estimate
from .codegen import emit
from .fabric import FabricConfig, profile


def compile_spec(spec, profile_name=None, config=None):
    graph = from_transformer_spec(spec)
    cfg = config or (profile(profile_name) if profile_name else FabricConfig())
    if spec.get('phase') == 'decode' and config is None and profile_name is None:
        cfg = FabricConfig(exec_mode='gemv', active_columns=2, active_lanes=8)
    schedule = compile_model(graph, cfg)
    return {'family': graph.family, 'nodes': len(graph.nodes),
            'schedule': emit(schedule, cfg), 'cost': estimate(schedule, cfg)}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Malleable V2 analytical compiler')
    parser.add_argument('--family', default='llama')
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--d-model', type=int, default=64)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--kv-heads', type=int, default=2)
    parser.add_argument('--head-dim', type=int, default=16)
    parser.add_argument('--d-ff', type=int, default=128)
    parser.add_argument('--vocab', type=int, default=256)
    parser.add_argument('--seq', type=int, default=128)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--phase', default='prefill')
    parser.add_argument('--profile', default=None)
    args = parser.parse_args(argv)
    spec = dict(family=args.family, n_layers=args.layers, d_model=args.d_model,
                n_heads=args.heads, n_kv_heads=args.kv_heads, head_dim=args.head_dim,
                d_ff=args.d_ff, vocab=args.vocab, seq=args.seq, batch=args.batch,
                phase=args.phase)
    print(json.dumps(compile_spec(spec, args.profile), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
