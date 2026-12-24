# Model Description Language

[Back to the README](../README.md) · [Architecture](architecture.md#model-description-language) · [File format](models.md#transformer-program-files)

MDL describes a causal decoder with tensor operations. All transformer
exports use this frontend, including the [standard decoder](../python/indranet_compiler/decoder.py)
and [Gemma 4 E4B text](../python/indranet_hf/gemma4.py). The compiler
accepts the resulting MDL source. Use `tfi.TransformerModel.load` with
the compiled program embedded in the checkpoint or saved alongside it as
a `.tfi` file.

## Compile a decoder

Build the [offline compiler](api.md#offline-compiler) and the Python
bindings. Run the example from the repository root with PyTorch installed.

```bash
export PYTHONPATH="$PWD/python:$PWD"
export TFI_COMPILER="$PWD/build/tfi_compile"
```

This example creates a small decoder and checks the compiled model against
the program embedded by the PyTorch exporter.

```python
import numpy as np
import tfi
from examples.mdl_decoder import decoder
from indranet import DecoderLM, ModelConfig
from indranet.export import export_model

cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=4, d_mlp=24,
                  n_layers=2, tie_embeddings=True, max_seq_len=32)
export_model(DecoderLM(cfg), "example.safetensors")
definition = decoder(32, 16, 4, 24, 2)
definition.compile("example.safetensors", "example.tfi")

model = tfi.TransformerModel.load_program("example.safetensors", "example.tfi")
direct = tfi.TransformerModel.load("example.safetensors")
tokens = [1, 7, 7, 2, 1]
np.testing.assert_array_equal(model.forward(tokens), direct.forward(tokens))
```

To inspect the exact definition the PyTorch exporter used for this model,
run the following with the same `cfg`.

```python
from indranet_compiler import decoder as standard_decoder
definition = standard_decoder(cfg.to_dict())
print(definition.parameters())
```

`definition.text` holds the MDL source. `compile` returns the compiled JSON.
Pass `compiler=path` to select an executable explicitly, or set `TFI_COMPILER`.
The default command is `tfi_compile`. With no output path, the compiler writes
to standard output. With no checkpoint, supply `max_seq_len` to specify
the context limit. The loader checks the weights when they are available.

To inspect the rewritten MLIR, save `definition.text` as `decoder.json` and run

```bash
"$TFI_COMPILER" example.safetensors --graph decoder.json -o example.tfi --dump-mlir 2>example.mlir
```

The file contains a forward schedule and reverse instructions. Model execution
requires only the weights and the compiled program. The same program works
with different prompts, hooks, analyses and devices.

## Define the computation

The [decoder example](../examples/mdl_decoder.py) shows a complete definition.
`@mdl.model` executes Python once to build the source. Static loops can expand
layers and choose different attention widths or windows per layer.

- Declare an integer `tokens` input and, when using RoPE, a `positions`
  input with the same row dimension. Use a fixed embedding table. Reuse
  a parameter to tie its weights.
- Mark the output of each residual block with `mdl.block(x)`. Blocks can
  have different equations. A single block can omit the marker. A named
  `blocks.i.hook_resid_post` result also defines a boundary.
- Return vocabulary logits from a linear projection, optionally followed
  by a soft cap. For a stateless model, returning the tensor alone suffices.
- For cached attention, concatenate each current K/V tensor to its
  `[kv_heads, past, width]` history along axis 1. Return
  `({"logits": logits}, updates)` with the updated histories keyed by
  `blocks.i.attn.k` and `blocks.i.attn.v`. A shared reader in a recognized
  decoder consumes the producer's complete result.
- Give a row-major intermediate a unique observation name with `.named(...)`.
  The standard query, key, value, pattern and context observations use
  `blocks.i.attn.hook_q`, `hook_k`, `hook_v`, `hook_pattern` and `hook_z`
  under the same prefix. Fused attention supplies these names automatically.

### A different block equation

This decoder has two residual blocks, shared weights and a branch used twice.
It has no attention or K/V state. The same loader, hooks and derivatives
work with both examples.

```python
import torch
from tfi import mdl
from indranet.export import save_safetensors

@mdl.model
def branched():
    tokens = mdl.input("tokens", ("rows",), "i64")
    table = mdl.parameter("table", (32, 8))
    w = mdl.parameter("matrix", (8, 8))
    x = mdl.embedding(tokens, table)
    for i in range(2):
        h = mdl.activate(mdl.linear(x, w), "tanh").named(f"branch{i}")
        center = mdl.reshape(mdl.mean(h), ("rows", 1))
        x = mdl.block(x + h * (h - center))
    return mdl.linear(x, table)

save_safetensors({"table": torch.randn(32, 8), "matrix": torch.randn(8, 8)},
                 "branch.safetensors")
branched().compile("branch.safetensors", "branch.tfi")
branch = tfi.TransformerModel.load_program("branch.safetensors", "branch.tfi")
metric, grads = tfi.metric_gradients(branch, tokens, -1, 7, 3, names=["branch0"])
```

### Operations and execution boundaries

| Kind | MDL expressions |
|---|---|
| Elementwise | `+`, `-`, `*`, `/`, `scale`, `activate`, `softcap` |
| Tensor layout | `identity`, `reshape`, `transpose`, `slice`, `concat` |
| Projections | `linear`, `matmul` or `@` |
| Normalization and reduction | `normalize`, `softmax`, `mean`, `sum` |
| Sequence operations | `embedding`, `sinusoidal`, `rope`, `alibi`, `causal_mask`, `state` |
| Block boundaries | `residual`, `block` |

`mean` and `sum` remove one static axis. Use `reshape` to restore a
singleton axis for broadcasting. Tensor arithmetic follows trailing-axis
broadcasting. A numeric factor works with multiplication or division by
a scalar. Linear and normalization weights must be parameters.

The standard decoder uses `mdl.sinusoidal(positions, width)` for fixed
input positions, `mdl.rope(x, positions, scaling=...)` for scaled rotary
embeddings and `mdl.alibi(scores)` for a linear attention bias. These
forms require a recognized decoder or attention block. A named
`mdl.residual(x, parallel=True)` marks parallel branches at a block
entry, including attention-only layers where the MLP branch is absent.

A new block can combine these operations without a new C++ model class.
The compiler keeps recognized regions optimized. It can also lower a
custom score transform such as `mdl.softcap(scores, 0.3)` before the
causal mask into separate operations. [Tests](../python/tests/test_mdl.py)
show both examples and compare their gradients to PyTorch.

The execution interface assumes token input, fixed-width residual
boundaries and one vocabulary output. Inside a block, row counts and
visible key counts may vary. Reshapes must preserve these boundaries.
A reduction over rows could mix prompts packed into the same batch, so
the compiler rejects it. The supported reduction along visible keys is
a causal masked softmax followed by a context product. A new recurrent
state type, a cross-block activation outside the residual and recognized
shared K/V paths, or a new primitive needs additional implementation.
The [Gemma definition](../python/indranet_hf/gemma4.py) uses specialized
regions for per-layer token inputs and shared K/V.

Both CPU and Metal execute individual tensor instructions and their
activation derivatives. The same program can mix these operations with
fused regions. An operation beyond the Metal indexing limits (eight
axes or signed 32-bit element counts) runs on the host, then recording
resumes. Recognized regions keep the existing optimized kernels.

## Observe and intervene

```python
site = "blocks.0.attn.hook_z"
logits, cache = model.run_with_cache(tokens, names=[site])
edited = model.forward(tokens, hooks={site: lambda z, name: z * 0})
metric, gradients = tfi.metric_gradients(model, tokens, -1, 7, 3, names=[site])
effects = tfi.patch(model, tokens, [1, 5, 7, 2, 1], "heads", -1, 7, 3)["effect"]
```

The gradient at `site` measures how the last-row logit difference between
tokens 7 and 3 changes with the captured activation. Exact patching replaces
selected activations and recomputes the affected rows. Hooks and output
selection remain runtime decisions.

## Gemma 4 E4B text

[Conversion](../python/indranet_hf/README.md#gemma-4-e4b-text) compiles the
definition and embeds the resulting program alongside the weights. The
following example runs directly from that file.

```python
import tfi

model = tfi.TransformerModel.load("gemma-4-e4b-it-text-fp16.safetensors", fp16=True)
kv = tfi.KVCache()
model.forward_cached([2, 3689, 563], kv)
logits = model.forward_cached([506, 5279], kv)
source = model.kv_source(24)
keys = kv.keys(source)
```

K/V edits belong at the producer. Its readers observe the edited values.
For FP16 models the cache rounds K/V to half precision. Compare split
decoding with a single cached pass to keep storage precision fixed.
CPU and Metal support the forward and reverse passes for shared K/V,
proportional rotation, unscaled value normalization and per-layer inputs.
All readers contribute to the gradient at the producer's K/V hooks.
