"""Emit MDL for the native unit tests using the exporters' actual definitions."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(root))
from indranet_compiler import decoder, mdl


@mdl.model
def branched():
    table = mdl.parameter("embed.weight", (50, 8))
    x = mdl.embedding(mdl.input("tokens", ("rows",), "i64"), table)
    for name in ("output", "residual"):
        h = mdl.activate(x, "tanh").named(name)
        x = mdl.block(x + h * h)
    return mdl.linear(x, table)


@mdl.model
def retry_inputs():
    table = mdl.parameter("embed.weight", (50, 8))
    x = mdl.embedding(mdl.input("tokens", ("rows",), "i64"), table)
    h = x + mdl.parameter("offset", (8,))
    # At eight tokens the mean would fit in the parameter's slot.
    y = h + mdl.reshape(mdl.mean(h), ("rows", 1))
    z = mdl.linear(y * 1.e6, mdl.parameter("projection", (8, 8)))
    return mdl.linear(mdl.block(x + z * 1.e-6), table)


@mdl.model
def mixed_attention():
    from indranet_compiler.decoder import attention
    tokens = mdl.input("tokens", ("rows",), "i64")
    positions = mdl.input("positions", ("rows",), "i64")
    table = mdl.parameter("embed.weight", (50, 8))
    x = mdl.embedding(tokens, table)
    updates = {}
    for i in range(2):
        site = f"blocks.{i}.attn."
        def split(t):
            return mdl.transpose(mdl.reshape(t, ("rows", 2, 4)), (1, 0, 2))
        def append(y, key):
            name = site + key
            updates[name] = mdl.concat(mdl.state(name, (2, "past", 4)), y, axis=1)
            return updates[name]
        q = mdl.rope(split(x), positions).named(site + "hook_q")
        k = append(mdl.rope(split(x * 0.75), positions), "k")
        v = append(split(mdl.activate(x, "sigmoid")), "v")
        if i == 0:
            # Extra elementwise score transform prevents contraction.
            scores = mdl.activate(q @ mdl.transpose(k, (0, 2, 1)), "tanh")
            p = mdl.softmax(mdl.causal_mask(scores, window=3))
            z = mdl.reshape(mdl.transpose(p @ v, (1, 0, 2)), ("rows", 8))
        else:
            z = attention(q, k, v, site=site, scale=0.5)
        h = mdl.softcap(x + z, 2).named(f"blocks.{i}.branch")
        x = mdl.block(x + mdl.normalize(h * h))
    return {"logits": mdl.linear(x, table)}, updates


if __name__ == "__main__":
    if sys.argv[1] == "retry_inputs":
        definition = retry_inputs()
    elif sys.argv[1] == "mixed_attention":
        definition = mixed_attention()
    elif sys.argv[1] == "branched":
        definition = branched()
    elif sys.argv[1] == "shared":
        # Import only the pure MDL definition, without the NumPy converter.
        sys.path.insert(0, str(root / "indranet_hf"))
        import gemma4
        definition = gemma4.decoder(dict(
            vocab_size=50, d_model=32, n_layers=3, n_heads=4, n_kv_heads=2, norm_eps=1e-5,
            d_mlp=48, per_layer_width=4, first_shared=2, layer_types=["a", "b", "a"],
            attention={"a": (8, 10000, 0.5, 0), "b": (8, 10000, 1, 0)}, final_logit_softcap=None))
    else:
        definition = decoder(json.loads(sys.argv[1]))
    print(definition.text)
