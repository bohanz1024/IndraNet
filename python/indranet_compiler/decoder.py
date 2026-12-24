"""Express the built-in PyTorch and Hugging Face decoders as tensor operations."""
from __future__ import annotations

from . import mdl


def attention(q, k, v, *, site, scale, window=0, cap=None, alibi=False):
    """Broadcast each KV head over its query group without copying history."""
    heads, rows, dim = q.shape
    kv, keys, _ = k.shape
    groups = heads // kv
    q = mdl.reshape(q, (kv, groups, rows, dim))
    k = mdl.reshape(k, (kv, 1, keys, dim))
    v = mdl.reshape(v, (kv, 1, keys, dim))
    scores = mdl.reshape(q @ mdl.transpose(k, (0, 1, 3, 2)), (heads, rows, keys))
    if scale != 1:
        scores = scores * scale
    if cap is not None:
        scores = mdl.softcap(scores, cap)
    if alibi:
        scores = mdl.alibi(scores)
    pattern = mdl.softmax(mdl.causal_mask(scores, window=window)).named(site + "hook_pattern")
    z = mdl.reshape(pattern, (kv, groups, rows, keys)) @ v
    z = mdl.transpose(mdl.reshape(z, (heads, rows, dim)), (1, 0, 2))
    return mdl.reshape(z.named(site + "hook_z"), (rows, heads * dim))


def _bias(c, part, key, width):
    bias = c["bias"]
    if bias is True or (bias and part in bias):
        return mdl.parameter(key + ".bias", (width,))
    return None


def _norm(x, c, key, *, qk=False):
    mode = c["norm"]
    if mode == "none":
        if not qk:
            return x
        mode = "rmsnorm"
    width = x.shape[-1]
    weight = mdl.parameter(key + ".weight", (width,))
    bias = _bias(c, "norm", key, width) if mode == "layernorm" else None
    return mdl.normalize(x, weight, bias, norm=mode, eps=c["norm_eps"])


def _block(x, positions, layer, c, updates):
    prefix = f"blocks.{layer}."
    rows, width = x.shape
    heads = c["n_heads"]
    kv = c["n_kv_heads"] or heads
    dim = c["d_head"] or width // heads
    post = c["norm_position"] == "post"
    sandwich = c["norm_position"] == "sandwich"

    def project(y, name, size, part):
        key = prefix + name
        weight = mdl.parameter(key + ".weight", (size, y.shape[-1]))
        return mdl.linear(y, weight, _bias(c, part, key, size))

    def split(y, key, count):
        y = project(y, "attn." + key + "_proj", count * dim, "qkv")
        y = mdl.transpose(mdl.reshape(y, (rows, count, dim)), (1, 0, 2))
        if key != "v":
            if c["qk_norm"]:
                y = _norm(y, c, prefix + "attn." + key + "_norm", qk=True)
            if c["positional"] == "rope":
                y = mdl.rope(y, positions, theta=c["rope_theta"], fraction=c["rope_fraction"],
                             scaling=c["rope_scaling"])
        return y

    def append(y, key):
        name = prefix + "attn." + key
        updates[name] = mdl.concat(mdl.state(name, (kv, "past", dim)), y, axis=1)
        return updates[name]

    def boundary(y, key):
        # A disabled post-norm still has a distinct output hook.
        return mdl.identity(y) if c["norm"] == "none" else _norm(y, c, key)

    def residual(y, branch, key, hook):
        if sandwich:
            branch = boundary(branch, key + "_post")
        y = y + branch.named(prefix + hook)
        return boundary(y, key) if post else y

    x = mdl.residual(x, parallel=c["parallel_residual"]).named(prefix + "hook_resid_pre")
    h = x if post else _norm(x, c, prefix + "ln1")
    q = split(h, "q", heads)
    k = append(split(h, "k", kv), "k")
    v = append(split(h, "v", kv), "v")
    scale = c["attn_scale"]
    z = attention(q, k, v, site=prefix + "attn.", scale=dim ** -0.5 if scale is None else scale,
                  window=c["sliding_window"] or 0, cap=c["attn_logit_softcap"],
                  alibi=c["positional"] == "alibi")
    mid = residual(x, project(z, "attn.o_proj", width, "o"), prefix + "ln1", "hook_attn_out")
    kind = c["mlp"]
    if kind == "none":
        return mid
    mid.named(prefix + "hook_resid_mid")
    h = x if c["parallel_residual"] else mid
    if not post:
        h = _norm(h, c, prefix + "ln2")
    mult = c["mlp_multiple_of"]
    default = 4 * width if kind == "mlp" else ((8 * width // 3 + mult - 1) // mult) * mult
    hidden = c["d_mlp"] or default
    up = project(h, "mlp.up", hidden, "mlp")
    activation = c["activation"]
    if kind == "mlp":
        y = mdl.activate(up, activation)
    else:
        if kind == "swiglu":
            activation = "silu"
        elif kind == "geglu" and not activation.startswith("gelu"):
            activation = "gelu"
        y = mdl.activate(project(h, "mlp.gate", hidden, "mlp"), activation) * up
    return residual(mid, project(y, "mlp.down", width, "mlp"), prefix + "ln2", "hook_mlp_out")


@mdl.model
def decoder(config):
    tokens = mdl.input("tokens", ("rows",), "i64")
    positions = mdl.input("positions", ("rows",), "i64")
    shape = (config["vocab_size"], config["d_model"])
    table = mdl.parameter("embed.weight", shape)
    x = mdl.embedding(tokens, table)
    if config["embed_scale"]:
        x = x * (shape[1] ** 0.5)
    if config["positional"] == "learned":
        pe = mdl.parameter("pos_embed.weight", (config["max_seq_len"], shape[1]))
        x = x + mdl.embedding(positions, pe)
    elif config["positional"] == "sinusoidal":
        x = x + mdl.sinusoidal(positions, shape[1])
    updates = {}
    overrides = config["layer_overrides"]
    for layer in range(config["n_layers"]):
        c = dict(config, **overrides.get(layer, overrides.get(str(layer), {})))
        x = mdl.block(_block(x, positions, layer, c, updates))
    if config["norm_position"] != "post":
        x = _norm(x, config, "ln_final")
    readout = table if config["tie_embeddings"] else mdl.parameter("unembed.weight", shape)
    logits = mdl.linear(x, readout)
    if config["final_logit_softcap"] is not None:
        logits = mdl.softcap(logits, config["final_logit_softcap"])
    return {"logits": logits}, updates
