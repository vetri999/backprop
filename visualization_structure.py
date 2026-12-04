"""VinciGPT visualization definition. Add future learning blocks here.

A block has a name and either nodes or child blocks.
A node is a variable key, or a dict with key, label and optional column.
Nodes in the same column are stacked; columns and blocks flow left to right.
"""
from transformer import SNAPSHOT, load_snapshot


BLOCKS = [
    {"node": {"key": "X", "label": "Input Tokens", "kind": "io"}},
    {"name": "Token Embeddings", "nodes": ["E"]},
    {"name": "Positional Encoding", "nodes": ["P"]},
    {"name": "Layer 1", "children": [
        {"name": "LN1", "nodes": [
            {"key": "ln1_g", "label": "γ₁"},
            {"key": "ln1_b", "label": "β₁"},
        ]},
        {"name": "Attention", "nodes": [
            "W_Q", "W_K", "W_V", {"key": "W_O", "column": 1},
        ]},
        {"name": "LN2", "nodes": [
            {"key": "ln2_g", "label": "γ₂"},
            {"key": "ln2_b", "label": "β₂"},
        ]},
        {"name": "MLP", "nodes": ["W_1", {"key": "W_2", "column": 1}]},
    ]},
    {"name": "LN_final", "nodes": [
        {"key": "lnf_g", "label": "γf"},
        {"key": "lnf_b", "label": "βf"},
    ]},
    {"name": "Output Projection", "nodes": ["W_out"]},
    {"node": {"key": "logits", "label": "Output Logits", "kind": "io"}},
]


def load_structure(snapshot_path=SNAPSHOT):
    """Return (block definitions, actual variable values) for the engine."""
    output = load_snapshot(snapshot_path)
    values = {**output["cache"], **output["params"], "X": output["X"], "logits": output["logits"]}

    # Ensure every trainable tensor is represented exactly once.
    def keys(blocks):
        for block in blocks:
            if "children" in block:
                yield from keys(block["children"])
            for node in block.get("nodes", []):
                yield node if isinstance(node, str) else node["key"]
            if "node" in block:
                node = block["node"]
                yield node if isinstance(node, str) else node["key"]

    visible = list(keys(BLOCKS))
    for name in output["params"]:
        if visible.count(name) != 1:
            raise ValueError(f"Expected exactly one node for parameter {name!r}.")

    # Future stages: supply their actual values here and append blocks above.
    def attach(node):
        spec = {"key": node} if isinstance(node, str) else dict(node)
        if spec["key"] in COMPUTATIONS:
            spec["computation"] = COMPUTATIONS[spec["key"]]
        return spec

    def attach_blocks(blocks):
        result = []
        for original in blocks:
            block = dict(original)
            if "children" in block:
                block["children"] = attach_blocks(block["children"])
            elif "nodes" in block:
                block["nodes"] = [attach(n) for n in block["nodes"]]
            else:
                block["node"] = attach(block["node"])
            result.append(block)
        return result

    return attach_blocks(BLOCKS), values


# Each recipe describes one local computation. The engine resolves index patterns
# against the selected output coordinate. '*' means all indices of that axis.
def operand(key, label, indices, show=True):
    return dict(key=key, label=label, indices=indices, show=show)


def computation(output, label, equation, operands, trace, axes=('b', 't', 'j'), operators=()):
    return dict(output=output, label=label, equation=equation, operands=operands,
                trace=trace, axes=list(axes), operators=list(operators))


def projection(source, weight, output, source_label, output_label):
    return computation(output, output_label, f'{output_label} = {source_label} @ {weight}', {
        'a': operand(source, source_label, ['b', 't', '*']),
        'w': operand(weight, weight, ['*', 'j']),
    }, 'dot({a}, {w})', operators=('×',))


def normalization(prefix, label):
    from transformer import EPS
    return computation(prefix+'_output', label,
        f'{label} = (x − mean(x)) / √(var(x) + {EPS:g}) × γ + β', {
        'row': operand(prefix+'_input', 'x', ['b', 't', '*']),
        'g': operand(prefix+'_g', 'γ', ['j']),
        'beta': operand(prefix+'_b', 'β', ['j']),
        'x': operand(prefix+'_input', 'x', ['b', 't', 'j'], False),
        'mean': operand(prefix+'_mean', 'mean(x)', ['b', 't', 0], False),
        'inv': operand(prefix+'_inv_std', '1 / √(var(x) + ε)', ['b', 't', 0], False),
    }, '({x} − {mean}) × {inv} × {g} + {beta}', operators=('normalize → ×', '+'))


COMPUTATIONS = {
    'E': computation('token_embedding', 'Token embedding', 'Token embedding[b,t,j] = E[X[b,t],j]', {
        'id': operand('X', 'Input token IDs (X)', ['b', 't']),
        'e': operand('E', 'E', [{'key': 'X', 'indices': ['b', 't']}, 'j']),
    }, 'E[{id}, {j}] = {e}', operators=('lookup',)),
    'P': computation('x0', 'x0', 'x0[b,t,j] = Token embedding[b,t,j] + P[t,j]', {
        'a': operand('token_embedding', 'Token embedding', ['b', 't', 'j']),
        'p': operand('P', 'P', ['t', 'j']),
    }, '{a} + {p}', operators=('+',)),
    'W_Q': projection('ln1_output', 'W_Q', 'Q', 'LN1 output', 'Q'),
    'W_K': projection('ln1_output', 'W_K', 'K', 'LN1 output', 'K'),
    'W_V': projection('ln1_output', 'W_V', 'V', 'LN1 output', 'V'),
    'W_O': projection('context', 'W_O', 'attention_out', 'Merged attention context', 'Attention output'),
    'W_1': projection('ln2_output', 'W_1', 'mlp_pre', 'LN2 output', 'MLP pre-activation'),
    'W_2': projection('mlp_activation', 'W_2', 'mlp_out', 'GELU output', 'MLP output'),
    'W_out': projection('lnf_output', 'W_out', 'logits', 'LN_final output', 'Logits'),
}
for prefix, label in [('ln1', 'LN1 output'), ('ln2', 'LN2 output'), ('lnf', 'LN_final output')]:
    COMPUTATIONS[prefix+'_g'] = COMPUTATIONS[prefix+'_b'] = normalization(prefix, label)
COMPUTATIONS['logits'] = COMPUTATIONS['W_out']
COMPUTATIONS['X'] = computation('X', 'Input token IDs', 'X[b,t]', {}, '{output}', ('b', 't'))
