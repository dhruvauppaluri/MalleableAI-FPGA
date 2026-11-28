from dataclasses import dataclass, field

OPS = ('embed', 'rms_norm', 'layer_norm', 'qkv', 'rope', 'attention', 'gqa', 'mqa',
       'out_proj', 'swiglu', 'gelu', 'residual', 'lm_head', 'argmax', 'prefetch')


@dataclass
class Node:
    op: str
    name: str
    inputs: tuple
    outputs: tuple
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError('unsupported operator ' + self.op)
        self.inputs = tuple(self.inputs)
        self.outputs = tuple(self.outputs)
        self.meta = dict(self.meta)


@dataclass
class Graph:
    family: str
    nodes: list
    attributes: dict = field(default_factory=dict)

    def names(self):
        produced = set()
        for node in self.nodes:
            for name in node.outputs:
                produced.add(name)
        return produced
