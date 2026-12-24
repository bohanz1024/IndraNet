"""A decoder composed from MDL primitives, including explicit growing KV state.

This example expects pre-norm RMSNorm, equal query and KV head counts, RoPE,
SwiGLU, no biases and tied embeddings. See docs/mdl.md for a complete run.
"""
from tfi import mdl


def block(x, positions, prefix, heads, hidden, updates):
    rows, width = x.shape
    head_dim = width // heads

    def norm(x, key):
        return mdl.normalize(x, mdl.parameter(prefix + key + ".weight", (width,)))

    def project(x, key, size):
        return mdl.linear(x, mdl.parameter(prefix + key + ".weight", (size, x.shape[-1])))

    def split(y):
        return mdl.transpose(mdl.reshape(y, (rows, heads, head_dim)), (1, 0, 2))

    def append(y, key):
        name = prefix + "attn." + key
        old = mdl.state(name, (heads, "past", head_dim))
        updates[name] = mdl.concat(old, y, axis=1)
        return updates[name]

    h = norm(x, "ln1")
    q, k, v = [project(h, "attn." + key + "_proj", width) for key in "qkv"]
    q = mdl.rope(split(q), positions)
    k = append(mdl.rope(split(k), positions), "k")
    v = append(split(v), "v")
    scores = (q @ mdl.transpose(k, (0, 2, 1))) * (head_dim ** -0.5)
    pattern = mdl.softmax(mdl.causal_mask(scores)).named(prefix + "attn.hook_pattern")
    z = mdl.transpose(pattern @ v, (1, 0, 2)).named(prefix + "attn.hook_z")
    x = (x + project(mdl.reshape(z, (rows, width)), "attn.o_proj", width)).named(prefix + "hook_resid_mid")

    h = norm(x, "ln2")
    gate = project(h, "mlp.gate", hidden)
    up = project(h, "mlp.up", hidden)
    post = (mdl.activate(gate, "silu") * up).named(prefix + "mlp.hook_post")
    return (x + project(post, "mlp.down", width)).named(prefix + "hook_resid_post")


@mdl.model
def decoder(vocab, width, heads, hidden, layers):
    tokens = mdl.input("tokens", ("rows",), "i64")
    positions = mdl.input("positions", ("rows",), "i64")
    table = mdl.parameter("embed.weight", (vocab, width))
    x = mdl.embedding(tokens, table)
    updates = {}
    for layer in range(layers):
        x = block(x, positions, f"blocks.{layer}.", heads, hidden, updates)
    x = mdl.normalize(x, mdl.parameter("ln_final.weight", (width,))).named("hook_final")
    return {"logits": mdl.linear(x, table)}, updates
