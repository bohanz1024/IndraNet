# Model Description Language

[API](api.md) · [Architecture](architecture.md#model-description-language) · [Decoder example](../examples/mdl_decoder.py)

Use `from tfi import mdl` to define a model in Python and run its graph in C++.
The definition describes one call, including its inputs, parameters, results and
next state. You can change input sizes, inspect activations and intervene on
different calls without recompiling. The runtime needs neither Python model
code nor LLVM.

| Goal | How to load | Result |
|---|---|---|
| Use generation, managed KV, lens or patching on a recognized decoder | `mdl.load(checkpoint)` or `program.bind(checkpoint)` | `tfi.TransformerModel` |
| Load an offline program | `mdl.load(checkpoint, "model.tfi")` | Decoder or explicit tensors, selected at load time |
| Supply positions, state and output seeds for an MDL decoder | `program.bind(checkpoint, explicit=True)` | `mdl.BoundProgram` |
| Run a custom tensor program or use in-memory parameters | `program.bind(weights=weights)` | `mdl.BoundProgram` |

Each definition produces a `Program`. Its `text` is portable JSON.
`program.save(path)` writes the definition. `program.lower()` produces a
scheduled v3 program with forward and reverse instructions using the native
library. `program.compile(checkpoint, path)` uses the offline MLIR compiler
and checks the parameter schema. Binding source directly derives the
instructions locally. A v1 decoder config already has its own specialized
schedule and uses the decoder interface.

## A recurrent model

Install [the bindings](api.md#build) or run `make python` and set
`PYTHONPATH=python:.` in the checkout. This example needs only NumPy and tfi.

```python
import numpy as np
from tfi import mdl

@mdl.model
def recurrence(width):
    x = mdl.input("x", ("steps", width))
    h = mdl.state("h", (width,))
    w = mdl.parameter("transition", (width, width))

    def step(item, previous, matrix):
        return mdl.activate(item + mdl.linear(previous, matrix), "tanh")

    history = mdl.scan(x, h, step, w).named("history")
    return {"y": history}, {"h": mdl.last(history)}

program = recurrence(4)
model = program.bind(weights={"transition": np.eye(4, dtype=np.float32)})
data = {"x": np.full((3, 4), 0.2, dtype=np.float32)}
initial = model.initial_state()
out, state, cache = model.forward(data, initial, names=["history"])
continued, _, _ = model.forward(data, state)
edited, _, _ = model.forward(data, initial, hooks={"history": lambda x, name: x * 0})
grads = model.gradients(data, {"y": np.ones_like(out["y"])}, initial)
print(out["y"], continued["y"], edited["y"], grads["transition"])
```

Each forward call returns three dictionaries. The first contains the requested
model outputs. The second holds the next state. Reuse it to continue, keep an
earlier state to branch, or discard it. The third contains captured values.
The original state stays unchanged. The edit above changes the whole stacked
history after the scan, including the value read by `last`.

`model.initial_state()` returns fresh zeros for fixed shapes and sets dynamic
axes to length zero. Use it for empty histories. Supply your own state when
a dynamic axis represents a nonempty batch or the initial values are learned.

## Writing a definition

- Python runs the definition once per call to the decorated function. Use
  functions for reusable blocks and ordinary loops for a known number of
  layers. Operations on symbolic tensors build the graph. Use explicit
  `cond` or `select` when an input decides which branch runs.
- `input(name, shape, dtype="f32")` accepts floating arrays or, for
  `dtype="i64"`, signed 64-bit integer arrays. Float inputs become FP32.
  `state(name, shape)` declares a floating tensor supplied on each call.
  `parameter(name, shape)` declares a floating parameter with static sizes.
  Repeat a name and shape to tie parameters. All other names are unique.
- A positive integer fixes a dimension. A string such as `"steps"` binds it
  at runtime. Every occurrence of that symbol in a call has the same size.
  Use `x.shape` to reuse dimensions. A scalar has shape `()`. A dynamic
  history can start empty when its first use is a concatenation.
- Return a tensor for a single `"output"`, a dictionary of named outputs,
  or a pair of outputs and state updates. Every state needs one update.
  Return the original state to preserve it. A growing state can return
  `concat(old, new, axis=...)` along a dynamic dimension.
- `x.named("site")` exposes a float result. Float inputs and incoming state
  already have names. A result dictionary key labels an output independently.
  To observe a separate point on one path use `identity(x).named("site")`.
  `model.hook_names()` lists the available points. Weight values and integer
  inputs are outside the activation stream.
- Pass `names=None` to capture all sites, a list to capture selected sites,
  or omit it to skip storage. `hooks` accepts callbacks or compatible
  [interventions](api.md#hook-shapes). `captures` accepts read callbacks.
  Edits precede captures. The general graph has no decoder position mapping
  or specialized attention row capture. Use tensor rows or expose a slice.
- `gradients(inputs, seeds, state=None, hooks=None)` computes the derivative
  of the sum of output–seed inner products. Seeds must match output shapes.
  The result contains gradients for named float values, inputs, state and
  parameters. Backward follows the branch and iterations that ran. It treats
  edits as activation replacements and does not differentiate Python code.
  To differentiate a returned state, also expose it as an output.

### Operations

| Operations | Semantics |
|---|---|
| `+`, `-`, `*`, `/`, unary `-`, `constant`, `scale` | Elementwise arithmetic with trailing-axis broadcasting and scalar floats |
| `@`, `matmul`, `linear(x, w, bias=None)`, `embedding(ids, w)` | Matrix products with broadcast batch axes, affine projections using `[out, in]` weights, row lookup |
| `normalize(x, weight=None, bias=None, norm="rmsnorm", eps=1e-5)` | Last-axis RMSNorm with optional scale. LayerNorm requires a scale and accepts a bias |
| `activate(x, mode)`, `softcap(x, cap)` | `relu`, `relu2`, `silu`, `sigmoid`, `tanh`, `gelu`, `gelu_tanh`, or a scaled tanh cap |
| `identity`, `reshape(x, shape)`, `transpose(x, axes)` | Reshape preserves the product of the static dimensions and the symbolic factors |
| `slice(x, axis, start, stop)`, `concat(*xs, axis=0)`, `last(x)` | Half-open slice with fixed nonnegative bounds, join along one axis, final element along axis zero |
| `sum(x, axis, keepdims=False)`, `mean`, `softmax(x, axis=-1)` | Single-axis reductions and normalization |
| `rope(x, positions, theta=10000, fraction=1)` | Rotate `[heads, rows, width]` using explicit integer positions |
| `causal_mask(scores, window=0)` | Right-align queries with visible keys, filling excluded scores with negative infinity before softmax |
| `select(flag, yes, no)`, `cond(flag, then_fn, else_fn, *args)` | Scalar int64 flag. Select takes two computed tensors. Cond executes one branch. Both branches return the same type and shape |
| `scan(sequence, initial, step, *args)` | Stack successive carries on axis zero. The body takes one item, the preceding carry and explicit captures |

Branches and scan bodies use their arguments and local operations. Pass
weights or outer tensors explicitly. Name the result in the enclosing graph
to observe it. The supported operations form a closed set. A new tensor
primitive needs a native implementation and a verification rule.

## A decoder with an explicit prefix

The [example](../examples/mdl_decoder.py) composes pre-norm attention, RoPE,
SwiGLU and a tied readout. The following example uses the PyTorch package
from this repository to create a matching checkpoint. Run it from the root.

```python
import numpy as np
from indranet import DecoderLM, ModelConfig
from indranet.export import export_model
from examples.mdl_decoder import decoder

cfg = ModelConfig(vocab_size=19, d_model=8, n_heads=2, d_mlp=16,
                  n_layers=2, max_seq_len=32, tie_embeddings=True)
export_model(DecoderLM(cfg), "example.safetensors")
program = decoder(19, 8, 2, 16, 2)
program.save("example.json")
model = program.bind("example.safetensors", explicit=True)
empty = model.initial_state()
tokens = {"tokens": np.array([3, 1, 7], np.int64), "positions": np.arange(3, dtype=np.int64)}
out, prefix, cache = model.forward(tokens, empty, names=["blocks.0.attn.hook_pattern"])
print(out["logits"].shape, prefix["blocks.0.attn.k"].shape)
```

Binding the same definition without `explicit=True` selects the native decoder.
To store its schedule for reuse, compile it once. The saved file also supports
explicit positions, state updates and gradients.

```python
import tfi

compiled = program.compile("example.safetensors", "example.tfi", compiler="build/compiler/tfi_compile")
decoder_model = compiled.bind("example.safetensors")
assert isinstance(decoder_model, tfi.TransformerModel)
np.testing.assert_allclose(decoder_model.forward([3, 1, 7]), out["logits"], atol=1e-5)
```

For a converted Qwen3-8B checkpoint, the same example supports grouped
attention, Q/K normalization and an independent output matrix.

```python
qwen = decoder(151936, 4096, 32, 12288, 36, kv_heads=8, head_dim=128,
               qk_norm=True, theta=1e6, eps=1e-6, tie_embeddings=False)
path = "qwen3-8b-instruct-fp16.safetensors"
compiled = qwen.compile(path, "qwen.tfi", compiler="build/compiler/tfi_compile")
model = compiled.bind(path, fp16=True)
```

The compiler recognizes complete causal decoders with tied or separate readouts,
RMSNorm, RoPE, explicit K/V concatenation, causal attention and a gated MLP.
It checks the actual operations, axes, shapes, outputs and state dependencies.
Different equations, unsupported layouts, extra outputs or a named activation
that the decoder cannot expose select `mdl.BoundProgram`. A malformed
saved mapping fails validation at load time.

The example also accepts `kv_sources={2: 0, 4: 1}` for a five-layer
decoder. Layer 2 reads layer 0's keys and values, and layer 4 reads
layer 1's. Each reader projects its own queries. Its checkpoint omits
the K/V projections and key normalization weights for that reader.
This sharing works independently of token-dependent per-layer inputs.
Use `model.kv_source(i)` to locate the producer for a K/V edit.

Exact patching can keep both kinds of dependency on Metal. A patch that
starts after a required producer reads its saved K/V. When supplying
a residual alone, start early enough to recompute every required producer.
Activation gradients from every reader accumulate at the producer. A read-only
layer has no independent K/V projection or K/V hook.

## Gemma 4 E4B text

[Convert the checkpoint](../python/indranet_hf/README.md#gemma-4-e4b-text)
first. This example uses the E4B-IT single-turn template with thinking disabled.
Load the checkpoint directly with `tfi.TransformerModel.load(path, fp16=True)`
or `indra`. To inspect and reuse an offline file, run the
[optional compiler](api.md#optional-offline-compiler) once.

```bash
build/compiler/tfi_compile gemma-4-e4b-it-text-fp16.safetensors -o gemma.tfi
build/indra generate gemma-4-e4b-it-text-fp16.safetensors --program gemma.tfi --fp16 --max-new 4 \
    --text $'<bos><|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n'
```

Use the same program from Python for cached generation and analysis.

```python
import tfi

path = "gemma-4-e4b-it-text-fp16.safetensors"
model = tfi.TransformerModel.load_program(path, "gemma.tfi", fp16=True)
tokenizer = tfi.Tokenizer.from_json(tfi.read_metadata(path)["tokenizer"])
prompt = "<bos><|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"
ids = tokenizer.encode(prompt, add_special_tokens=False)
print(tokenizer.decode(tfi.generate(model, ids, max_new_tokens=16)))
assert model.kv_source(40) == 22
```

For explicit state, custom positions or seeded gradients, bind the same MDL
description using the tensor interface. This loop captures a residual
and continues the sequence by passing only new tokens.

```python
import numpy as np
import tfi

path = "gemma-4-e4b-it-text-fp16.safetensors"
model = tfi.mdl.BoundProgram.load(path, fp16=True)
tokenizer = tfi.Tokenizer.from_json(tfi.read_metadata(path)["tokenizer"])
prompt = "<bos><|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n"
ids = tokenizer.encode(prompt, add_special_tokens=False)
state, start, answer = model.initial_state(), 0, []
for step in range(16):
    args = {"tokens": np.array(ids, np.int64), "positions": np.arange(start, start + len(ids), dtype=np.int64)}
    out, state, captures = model.forward(args, state, names=["blocks.23.hook_resid_post"])
    start += len(ids)
    token = int(out["logits"][-1].argmax())
    if token in (1, 106, 50):
        break
    answer.append(token)
    ids = [token]
print(tokenizer.decode(answer))
```

The [definition](../python/indranet_hf/gemma4.py) uses zero-based layer
indices. Layers 0–23 write K/V state shaped `[kv_heads, past, head_dim]`.
Layers 24–41 read the last producer of the same attention type, layer 22
for sliding attention or 23 for global attention. Edit `attn.hook_k` or
`attn.hook_v` at the producer to affect all consumers. Every layer exposes
`attn.hook_pattern`, `attn.hook_z`, residual, MLP and per-layer input/output
sites. Call `model.hook_names()` to list them. The sliding mask limits visibility
to 512 positions. The explicit state still retains the full history and the
graph materializes attention scores, so large prompts can require substantial
memory.

Use `tfi.metric_gradients`, attribution or mixed patching, and the Jacobian
lens directly on the decoder. The per-layer branch requires the original
tokens or a baseline with the saved side inputs. A residual alone cannot
reconstruct those inputs. Its reverse pass uses CPU derivatives. Generation
and exact patching retain the optimized Metal paths. The explicit
`BoundProgram.gradients` API also computes parameter gradients, which can
consume tens of gigabytes on the full checkpoint.
For small causal effects, use FP32 with the same device and precision for
both baselines and edits. FP16 decoder caches round K/V at each layer.

## Offline compilation and deployment

Build [tfi_compile](api.md#optional-offline-compiler) and use either interface.

```bash
build/compiler/tfi_compile example.safetensors --graph example.json -o example.tfi --dump-mlir
```

```python
import tfi

compiled = program.compile("example.safetensors", "example.tfi", compiler="build/compiler/tfi_compile")
model = tfi.mdl.BoundProgram.load("example.safetensors", "example.tfi", fp16=True)
```

The default compiler comes from `TFI_COMPILER` or `tfi_compile` on the search
path. Inspect `model.tfi` for the [instruction format](models.md#mdl-program-files).
Use `mdl.verify_program(text)` to check an MDL definition or its saved
instructions without binding weights. Reuse one file with different weights
of the same schema. Both scheduled and unscheduled programs load in C++.

```cpp
#include <tfi/program.h>

int main() {
    auto model = tfi::Program::load("example.safetensors", "example.tfi");
    tfi::ProgramInputs inputs{{"tokens", tfi::IntTensor{{3}, {3, 1, 7}}},
                            {"positions", tfi::IntTensor{{3}, {0, 1, 2}}}};
    auto result = model.forward(inputs, model.initial_state());
    return result.outputs.at("logits").size(-1) == 19 ? 0 : 1;
}
```

The general runtime can offload bound linear projections to Metal. Other
operations and the reverse pass use CPU math. Weight storage and half-input
fallback follow the engine's precision rules. A composed decoder can
materialize full attention scores and copy its prefix on each call. The
specialized decoder retains the fused, resident and cache-aware execution
paths. Adding an architecture also requires a matching weight layout,
configuration and any tokenizer conversion needed by the application.
