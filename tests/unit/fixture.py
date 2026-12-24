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


if __name__ == "__main__":
    if sys.argv[1] == "branched":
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
