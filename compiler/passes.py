from collections import Counter

from .graph import Graph, Node


def fuse_qkv_rope(graph):
    nodes = []
    skip = set()
    uses = Counter(value for node in graph.nodes for value in node.inputs)
    for i, node in enumerate(graph.nodes):
        if i in skip:
            continue
        nxt = graph.nodes[i + 1] if i + 1 < len(graph.nodes) else None
        if node.op == 'qkv' and nxt is not None and nxt.op == 'rope' and nxt.inputs == node.outputs:
            meta = dict(node.meta)
            meta.update(nxt.meta)
            meta['fused'] = ('qkv', 'rope')
            outputs = nxt.outputs + tuple(value for value in node.outputs if uses[value] > 1)
            nodes.append(Node('qkv', node.name + '+rope', node.inputs, outputs, meta))
            skip.add(i + 1)
        else:
            nodes.append(node)
    return Graph(graph.family, nodes, graph.attributes)


def tile_attention(graph, tile=64):
    nodes = []
    for node in graph.nodes:
        if node.op in ('attention', 'gqa', 'mqa'):
            seq = int(node.meta.get('seq', graph.attributes.get('seq', 1)))
            meta = dict(node.meta)
            meta['tile'] = max(1, int(tile))
            meta['tiles'] = (seq + meta['tile'] - 1) // meta['tile']
            meta['streaming'] = True
            nodes.append(Node(node.op, node.name, node.inputs, node.outputs, meta))
        else:
            nodes.append(node)
    return Graph(graph.family, nodes, graph.attributes)


def fuse_residual_norm(graph):
    nodes = []
    skip = set()
    uses = Counter(value for node in graph.nodes for value in node.inputs)
    for i, node in enumerate(graph.nodes):
        if i in skip:
            continue
        nxt = graph.nodes[i + 1] if i + 1 < len(graph.nodes) else None
        if (node.op == 'residual' and nxt is not None and nxt.op in ('rms_norm', 'layer_norm')
                and nxt.inputs == node.outputs):
            meta = dict(nxt.meta)
            meta['fused'] = ('residual', nxt.op)
            outputs = nxt.outputs + tuple(value for value in node.outputs if uses[value] > 1)
            nodes.append(Node(nxt.op, node.name + '+' + nxt.op, node.inputs, outputs, meta))
            skip.add(i + 1)
        else:
            nodes.append(node)
    return Graph(graph.family, nodes, graph.attributes)


def inject_prefetch(graph):
    nodes = []
    for node in graph.nodes:
        if node.op in ('qkv', 'out_proj', 'swiglu', 'lm_head', 'attention', 'gqa', 'mqa'):
            nodes.append(Node('prefetch', node.name + '_pf', node.inputs, node.inputs,
                              {'for': node.name, 'bytes': _bytes(node, graph)}))
        nodes.append(node)
    return Graph(graph.family, nodes, graph.attributes)


def _bytes(node, graph):
    d = int(graph.attributes.get('d_model', 1))
    seq = int(graph.attributes.get('seq', 1))
    batch = int(graph.attributes.get('batch', 1))
    if node.op == 'lm_head':
        return batch * d * int(node.meta.get('vocab', 1))
    if node.op in ('attention', 'gqa', 'mqa'):
        return batch * seq * d
    return batch * d * d
