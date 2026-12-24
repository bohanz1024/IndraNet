"""Compose a causal decoder from MDL primitives with explicit growing KV state.

The decoder uses pre-norm RMSNorm, RoPE and SwiGLU without biases. It can
express grouped attention, Q/K normalization and a separate readout, as in
Qwen3. For cross-layer sharing, kv_sources maps each reader to its earlier
K/V producer. See docs/mdl.md for a complete run.
"""
from indranet_compiler import mdl


def attention(q, k, v, site):
    heads, rows, dim = q.shape
    kv, keys, _ = k.shape
    # Share each KV head across a group of queries without repeating its history.
    if kv != heads:
        q = mdl.reshape(q, (kv, heads // kv, rows, dim))
        k = mdl.reshape(k, (kv, 1, keys, dim))
        v = mdl.reshape(v, (kv, 1, keys, dim))
        scores = mdl.reshape(q @ mdl.transpose(k, (0, 1, 3, 2)), (heads, rows, keys))
    else:
        scores = q @ mdl.transpose(k, (0, 2, 1))
    pattern = mdl.softmax(mdl.causal_mask(scores * (dim ** -0.5))).named(site + "hook_pattern")
    if kv != heads:
        z = mdl.reshape(pattern, (kv, heads // kv, rows, keys)) @ v
        z = mdl.reshape(z, (heads, rows, dim))
    else:
        z = pattern @ v
    z = mdl.transpose(z, (1, 0, 2)).named(site + "hook_z")
    return mdl.reshape(z, (rows, heads * dim))


def block(x, positions, prefix, heads, hidden, updates, kv_heads, head_dim, qk_norm, eps, theta, kv_source=None):
    rows, width = x.shape

    def norm(x, key):
        return mdl.normalize(x, mdl.parameter(prefix + key + ".weight", (x.shape[-1],)), eps=eps)

    def project(x, key, size):
        return mdl.linear(x, mdl.parameter(prefix + key + ".weight", (size, x.shape[-1])))

    def projection(key, count):
        y = project(h, "attn." + key + "_proj", count * head_dim)
        return mdl.transpose(mdl.reshape(y, (rows, count, head_dim)), (1, 0, 2))

    def append(y, key):
        name = prefix + "attn." + key
        old = mdl.state(name, (kv_heads, "past", head_dim))
        updates[name] = mdl.concat(old, y, axis=1)
        return updates[name]

    h = norm(x, "ln1")
    q = projection("q", heads)
    if kv_source is None:
        k, v = projection("k", kv_heads), projection("v", kv_heads)
    if qk_norm:
        q = norm(q, "attn.q_norm")
        if kv_source is None:
            k = norm(k, "attn.k_norm")
    q = mdl.rope(q, positions, theta=theta)
    if kv_source is None:
        k = append(mdl.rope(k, positions, theta=theta), "k")
        v = append(v, "v")
    else:
        # Read the producer's full history, including its current rows.
        source = f"blocks.{kv_source}.attn."
        k, v = updates[source + "k"], updates[source + "v"]
    z = attention(q, k, v, prefix + "attn.")
    x = (x + project(z, "attn.o_proj", width)).named(prefix + "hook_resid_mid")

    h = norm(x, "ln2")
    gate = project(h, "mlp.gate", hidden)
    up = project(h, "mlp.up", hidden)
    post = (mdl.activate(gate, "silu") * up).named(prefix + "mlp.hook_post")
    return (x + project(post, "mlp.down", width)).named(prefix + "hook_resid_post")


@mdl.model
def decoder(vocab, width, heads, hidden, layers, *, kv_heads=None, head_dim=None, qk_norm=False,
            eps=1e-5, theta=10000, tie_embeddings=True, kv_sources=None):
    tokens = mdl.input("tokens", ("rows",), "i64")
    positions = mdl.input("positions", ("rows",), "i64")
    table = mdl.parameter("embed.weight", (vocab, width))
    x = mdl.embedding(tokens, table)
    updates = {}
    for layer in range(layers):
        source = kv_sources.get(layer) if kv_sources else None
        x = block(x, positions, f"blocks.{layer}.", heads, hidden, updates,
                  kv_heads or heads, head_dim or width // heads, qk_norm, eps, theta, source)
    x = mdl.normalize(x, mdl.parameter("ln_final.weight", (width,)), eps=eps).named("hook_final")
    readout = table if tie_embeddings else mdl.parameter("unembed.weight", (vocab, width))
    return {"logits": mdl.linear(x, readout)}, updates
