# Model Description Language

[API](api.md) · [Architecture](architecture.md#model-description-language) · [Decoder example](../examples/mdl_decoder.py)

Use `from tfi import mdl` to define a model in Python and run its graph in C++.
The definition describes one call, including its inputs, parameters, results and
next state. You can change input sizes, inspect activations and intervene on
different calls without recompiling. The runtime needs neither Python model
code nor LLVM.

| Goal | Definition | Bound model |
|---|---|---|
| Run a specialized decoder with generation, KV caches, lens or patching | `mdl.decoder(checkpoint)` with a v1 config | `tfi.TransformerModel` |
| Load a checkpoint containing a graph, including Gemma 4 E4B text | `mdl.decoder(checkpoint)` with an embedded v2 program | `tfi.GraphModel` |
| Compose tensor operations, pass explicit state and inspect results or gradients | `@mdl.model` | `tfi.GraphModel` |

Each definition produces a `Program`. Its `text` is portable JSON. Use `save`
to write it, `bind` to attach weights, or `compile` to produce an offline
schedule. A model built with `@mdl.model` remains a general graph even if it
implements the same equations as a supported decoder.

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
model = program.bind("example.safetensors")
empty = model.initial_state()
tokens = {"tokens": np.array([3, 1, 7], np.int64), "positions": np.arange(3, dtype=np.int64)}
out, prefix, cache = model.forward(tokens, empty, names=["blocks.0.attn.hook_pattern"])
print(out["logits"].shape, prefix["blocks.0.attn.k"].shape)
```

For the same checkpoint, `mdl.decoder("example.safetensors").bind("example.safetensors")`
returns the optimized transformer. Use it for decoder-specific analysis,
generation, batched suffixes and partial recomputation.

## Gemma 4 E4B text

[Convert the checkpoint](../python/indranet_hf/README.md#gemma-4-e4b-text)
first. This example uses the E4B-IT single-turn template with thinking disabled.
It captures a residual and continues the sequence by passing only new tokens.

```python
import numpy as np
import tfi

path = "gemma-4-e4b-it-text-fp16.safetensors"
model = tfi.GraphModel.load(path, fp16=True)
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

## Offline compilation and deployment

Build [tfi_compile](api.md#optional-offline-compiler) and use either interface.

```bash
build/compiler/tfi_compile example.safetensors --graph example.json -o example.tfi --dump-mlir
```

```python
import tfi

compiled = program.compile("example.safetensors", "example.tfi", compiler="build/compiler/tfi_compile")
model = tfi.GraphModel.load("example.safetensors", "example.tfi", fp16=True)
```

The default compiler comes from `TFI_COMPILER` or `tfi_compile` on the search
path. The compiler verifies the parameter names and shapes, then records a
schedule. Reuse one file with different weights of the same schema. Both
scheduled and unscheduled programs load directly in C++.

```cpp
#include <tfi/graph.h>

int main() {
    auto model = tfi::GraphModel::load("example.safetensors", "example.tfi");
    tfi::GraphInputs inputs{{"tokens", tfi::IntTensor{{3}, {3, 1, 7}}},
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
