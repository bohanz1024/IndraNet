# Model Description Language

[Back to the README](../README.md) · [Architecture](architecture.md#model-description-language) · [File format](models.md#transformer-program-files)

MDL describes a causal decoder with tensor operations. Use it to express a
decoder whose projections, normalizations, residual paths or attention state
need an explicit definition. If a checkpoint already contains an IndraNet
configuration or a compiled decoder, load it with `tfi.TransformerModel.load`.

## Compile a decoder

Build the [offline compiler](api.md#optional-offline-compiler) and the Python
bindings. Run the example from the repository root with PyTorch installed.

```bash
export PYTHONPATH="$PWD/python:$PWD"
export TFI_COMPILER="$PWD/build/compiler/tfi_compile"
```

This example creates a small decoder and checks the compiled model against
the same weights loaded from their configuration.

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

- Declare integer `tokens` and `positions` inputs with a common row dimension.
  Parameters have fixed shapes. Use the same tensor for tied weights.
- A symbolic dimension represents a row count that varies between requests.
  Reshapes must preserve the fixed element count and symbolic factors.
- Each K/V producer appends the current rows to an incoming history using
  `mdl.concat`. Return a `{"logits": logits}` mapping and a mapping from
  state names to the updated histories. A reader uses its producer's
  complete result, including the current rows. It needs no extra state.
- Use `.named(...)` for a supported [hook point](api.md). The compiler checks
  that each named result has the right meaning. Binding supplies the public
  hook names whether or not the definition spells them out.

The compiler accepts the decoder equations in the example and the
[Gemma text definition](../python/indranet_hf/gemma4.py). These include
grouped queries, optional Q/K normalization, full and windowed attention,
rotary embeddings, gated MLPs, tied or separate readouts, shared K/V and
per-layer token inputs. A well-shaped tensor expression can still fall
outside this set. Unsupported equations, observations, state updates and
extra outputs fail compilation.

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
Metal supports the forward pass. The reverse pass for shared K/V,
proportional rotation, unscaled value normalization or per-layer inputs
currently runs on the CPU.
