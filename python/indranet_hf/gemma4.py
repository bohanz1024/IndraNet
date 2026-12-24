"""The Gemma 4 E4B text decoder. All tensor operations are standard MDL."""
from __future__ import annotations

from tfi import mdl


def _rotate(x, positions, theta, fraction):
    # Proportional RoPE uses the full head width for both the frequencies
    # and the distance between paired coordinates. Keep the inactive pairs.
    rotated = mdl.rope(x, positions, theta=theta)
    half = x.shape[-1] // 2
    count = int(half * fraction)
    if count == half:
        return rotated
    return mdl.concat(mdl.slice(rotated, -1, 0, count), mdl.slice(x, -1, count, half),
                      mdl.slice(rotated, -1, half, half + count), mdl.slice(x, -1, half + count, 2 * half), axis=-1)


def _attention(q, k, v, window, site):
    # Keep grouped query heads together. Broadcast the KV group axis instead
    # of expanding every stored key and value to the query head count.
    heads, rows, width = q.shape
    kv, keys, _ = k.shape
    groups = heads // kv
    q = mdl.reshape(q, (kv, groups, rows, width))
    k = mdl.reshape(k, (kv, 1, keys, width))
    v = mdl.reshape(v, (kv, 1, keys, width))
    scores = mdl.reshape(q @ mdl.transpose(k, (0, 1, 3, 2)), (heads, rows, keys))
    # Gemma 4 normalizes Q and K and uses a score multiplier of 1.
    pattern = mdl.softmax(mdl.causal_mask(scores, window=window)).named(site + "hook_pattern")
    z = mdl.reshape(pattern, (kv, groups, rows, keys)) @ v
    z = mdl.transpose(mdl.reshape(z, (heads, rows, width)), (1, 0, 2)).named(site + "hook_z")
    return mdl.reshape(z, (rows, heads * width))


@mdl.model
def decoder(c):
    tokens = mdl.input("tokens", ("rows",), "i64")
    positions = mdl.input("positions", ("rows",), "i64")
    rows = tokens.shape[0]
    layers, width, side = c["n_layers"], c["d_model"], c["per_layer_width"]
    heads, kv, eps = c["n_heads"], c["n_kv_heads"], c["norm_eps"]
    updates, shared = {}, {}

    def norm(x, key):
        return mdl.normalize(x, mdl.parameter(key + ".weight", (x.shape[-1],)), eps=eps)

    def project(x, key, size):
        return mdl.linear(x, mdl.parameter(key + ".weight", (size, x.shape[-1])))

    def per_layer_inputs(x):
        table = mdl.parameter("embed_tokens_per_layer.weight", (c["vocab_size"], layers * side))
        token_part = mdl.embedding(tokens, table) * (side ** 0.5)
        projection = project(x, "per_layer_model_projection", layers * side) * (width ** -0.5)
        projection = norm(mdl.reshape(projection, (rows, layers, side)), "per_layer_projection_norm")
        return (mdl.reshape(projection, (rows, layers * side)) + token_part) * (2 ** -0.5)

    def append(x, key):
        old = mdl.state(key, (kv, "past", x.shape[-1]))
        updates[key] = mdl.concat(old, x, axis=1)
        return updates[key]

    table = mdl.parameter("embed_tokens.weight", (c["vocab_size"], width))
    x = (mdl.embedding(tokens, table) * (width ** 0.5)).named("hook_embed")
    inputs = per_layer_inputs(x)
    for i, kind in enumerate(c["layer_types"]):
        layer, site = f"layers.{i}.", f"blocks.{i}."
        attn, hook = layer + "self_attn.", site + "attn."
        dim, theta, fraction, window = c["attention"][kind]

        def split(y, count):
            return mdl.transpose(mdl.reshape(y, (rows, count, dim)), (1, 0, 2))

        x = mdl.identity(x).named(site + "hook_resid_pre")
        h = norm(x, layer + "input_layernorm").named(site + "hook_attn_in")
        q = project(h, attn + "q_proj", heads * dim)
        if i < c["first_shared"]:
            k = project(h, attn + "k_proj", kv * dim)
            v = project(h, attn + "v_proj", kv * dim)
        q = _rotate(norm(split(q, heads), attn + "q_norm"), positions, theta, fraction).named(hook + "hook_q")
        if i < c["first_shared"]:
            k = _rotate(norm(split(k, kv), attn + "k_norm"), positions, theta, fraction)
            v = mdl.normalize(split(v, kv), eps=eps)
            shared[kind] = (append(k.named(hook + "hook_k"), hook + "k"),
                            append(v.named(hook + "hook_v"), hook + "v"))
        k, v = shared[kind]
        z = _attention(q, k, v, window, hook)
        h = norm(project(z, attn + "o_proj", width), layer + "post_attention_layernorm")
        x = (x + h.named(site + "hook_attn_out")).named(site + "hook_resid_mid")

        h = norm(x, layer + "pre_feedforward_layernorm").named(site + "hook_mlp_in")
        gate = project(h, layer + "mlp.gate_proj", c["d_mlp"]).named(site + "mlp.hook_pre")
        up = project(h, layer + "mlp.up_proj", c["d_mlp"]).named(site + "mlp.hook_up")
        post = (mdl.activate(gate, "gelu_tanh") * up).named(site + "mlp.hook_post")
        h = norm(project(post, layer + "mlp.down_proj", width), layer + "post_feedforward_layernorm")
        x = x + h.named(site + "hook_mlp_out")

        ple = mdl.slice(inputs, 1, i * side, (i + 1) * side).named(site + "hook_per_layer_input")
        gate = mdl.activate(project(x, layer + "per_layer_input_gate", side), "gelu_tanh")
        h = project(ple * gate, layer + "per_layer_projection", width)
        h = norm(h, layer + "post_per_layer_input_norm").named(site + "hook_per_layer_out")
        x = ((x + h) * mdl.parameter(layer + "layer_scalar", (1,))).named(site + "hook_resid_post")

    logits = mdl.linear(norm(x, "norm").named("hook_final"), table)
    if c["final_logit_softcap"] is not None:
        logits = mdl.softcap(logits, c["final_logit_softcap"])
    return {"logits": logits}, updates
