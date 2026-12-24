"""Define a causal decoder with tensor operations and compile it offline."""
from __future__ import annotations

import json
import os
import subprocess
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from numbers import Real
from pathlib import Path

__all__ = [
    "Definition", "Tensor", "model", "input", "state", "parameter", "identity", "residual", "block",
    "matmul", "linear", "embedding", "normalize", "activate", "scale", "softcap", "reshape", "transpose",
    "softmax", "sum", "mean", "slice", "concat", "causal_mask", "sinusoidal", "alibi", "rope",
]


@dataclass(frozen=True)
class Definition:
    """MDL source. Only the compiled program is consumed by TransformerModel."""

    text: str

    def parameters(self):
        """Return each declared weight name and its static shape."""
        return {v["name"]: tuple(v["shape"]) for v in json.loads(self.text)["values"] if v["op"] == "param"}

    def compile(self, checkpoint=None, output=None, *, compiler=None, dump_mlir=False, max_seq_len=None):
        """Compile and return native program JSON, optionally saving it alongside a checkpoint."""
        tool = compiler or os.environ.get("TFI_COMPILER", "tfi_compile")
        cmd = [tool]
        if checkpoint is not None:
            cmd.append(checkpoint)
        cmd.extend(["--graph", "-", "-o", output if output is not None else "-"])
        if max_seq_len is not None:
            cmd.extend(["--max-seq-len", str(max_seq_len)])
        if dump_mlir:
            cmd.append("--dump-mlir")
        result = subprocess.run(cmd, check=True, input=self.text, stdout=subprocess.PIPE, text=True)
        return result.stdout if output is None else Path(output).read_text(encoding="utf-8")


_current = ContextVar("tfi.mdl", default=None)


def _graph():
    graph = _current.get()
    if graph is None:
        raise RuntimeError("define tensors inside an @mdl.model function")
    return graph


class _Graph:
    def __init__(self):
        self.values = []
        self.blocks = 0
        self.parameters = {}
        self.symbols = {}

    def shape(self, dims):
        result = []
        for dim in dims:
            if isinstance(dim, str) and dim:
                dim = self.symbols.setdefault(dim, -len(self.symbols) - 1)
            if type(dim) is not int or (dim <= 0 and dim not in self.symbols.values()):
                raise ValueError("use a positive integer or a dimension name")
            result.append(dim)
        return tuple(result)

    def result(self, result):
        outputs, updates = result if isinstance(result, tuple) else (result, {})
        if isinstance(outputs, Tensor):
            outputs = {"logits": outputs}

        def references(items):
            if not isinstance(items, dict) or not all(isinstance(k, str) for k in items):
                raise TypeError("expected a dictionary of string names and tensors")
            return {key: self.ref(value) for key, value in items.items()}

        return dict(format="tfi.mdl", values=self.values, outputs=references(outputs),
                    state=references(updates))

    def ref(self, tensor):
        if not isinstance(tensor, Tensor) or tensor._owner is not self:
            raise TypeError("expected a tensor from this decoder definition")
        return tensor._id


def model(fn):
    """Build a decoder definition using Python to expand static layers."""
    @wraps(fn)
    def build(*args, **kwargs):
        graph = _Graph()
        token = _current.set(graph)
        try:
            root = graph.result(fn(*args, **kwargs))
        finally:
            _current.reset(token)
        text = json.dumps(root, allow_nan=False, separators=(",", ":"))
        return Definition(text)

    return build


@dataclass(frozen=True, eq=False)
class Tensor:
    """A symbolic result. Shapes are tuples with negative IDs for dynamic axes."""

    _owner: _Graph
    _id: int
    shape: tuple
    dtype: str

    def named(self, name):
        """Identify a supported observation point for captures and edits."""
        node = self._owner.values[_graph().ref(self)]
        if not isinstance(name, str) or not name:
            raise ValueError("a named result needs a nonempty string")
        if node["name"] and node["name"] != name:
            raise ValueError("use identity to create another named result")
        node["name"] = name
        return self

    def __bool__(self):
        raise TypeError("symbolic data cannot drive Python control flow")

    def __eq__(self, other):
        raise TypeError("symbolic tensors do not support Python equality")

    def __add__(self, other):
        return _binary("add", self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return _binary("subtract", self, other)

    def __truediv__(self, other):
        return scale(self, 1 / other) if isinstance(other, Real) else _binary("divide", self, other)

    def __mul__(self, other):
        return scale(self, other) if isinstance(other, Real) else _binary("multiply", self, other)

    __rmul__ = __mul__

    def __matmul__(self, other):
        return matmul(self, other)


def _emit(op, *args, shape=None, name="", dtype="f32", **attrs):
    g = _graph()
    inputs = [g.ref(arg) for arg in args]
    shape = args[0].shape if shape is None else tuple(shape)
    g.values.append(dict(op=op, inputs=inputs, name=name, shape=shape, dtype=dtype, attrs=attrs))
    return Tensor(g, len(g.values) - 1, shape, dtype)


def input(name, shape, dtype="f32"):
    return _emit("input", shape=_graph().shape(shape), name=name, dtype=dtype)


def state(name, shape):
    return _emit("state", shape=_graph().shape(shape), name=name)


def parameter(name, shape):
    """Repeated declarations of the same parameter tie its weights."""
    g = _graph()
    shape = g.shape(shape)
    if name not in g.parameters:
        g.parameters[name] = _emit("param", shape=shape, name=name)
    if g.parameters[name].shape != shape:
        raise ValueError(f"conflicting shapes for {name}")
    return g.parameters[name]


def _broadcast(a, b):
    a, b = sorted((a, b), key=len)
    return tuple(j if i == 1 else i for i, j in zip((1,) * (len(b) - len(a)) + a, b))


def _binary(op, a, b):
    return _emit(op, a, b, shape=_broadcast(a.shape, b.shape))


def identity(x):
    return _emit("identity", x)


def residual(x, *, parallel=False):
    """Mark a block input and its residual wiring, including attention-only blocks."""
    return _emit("residual", x, parallel=parallel)


def block(x):
    """Mark a residual boundary for suffix execution, patching and caching."""
    graph = _graph()
    name = f"blocks.{graph.blocks}.hook_resid_post"
    graph.blocks += 1
    source = graph.values[graph.ref(x)]
    if source["op"] == "embedding" or source["name"]:
        x = identity(x)
    return x.named(name)


def matmul(x, y):
    if min(len(x.shape), len(y.shape)) < 2:
        raise ValueError("matmul requires at least two axes per operand")
    shape = _broadcast(x.shape[:-2], y.shape[:-2]) + (x.shape[-2], y.shape[-1])
    return _emit("matmul", x, y, shape=shape)


def linear(x, weight, bias=None):
    args = (x, weight) if bias is None else (x, weight, bias)
    return _emit("linear", *args, shape=x.shape[:-1] + (weight.shape[0],))


def embedding(tokens, weight):
    return _emit("embedding", tokens, weight, shape=tokens.shape + (weight.shape[-1],))


def normalize(x, weight=None, bias=None, *, norm="rmsnorm", eps=1e-5):
    if weight is None and bias is not None:
        raise ValueError("a normalization bias requires a scale")
    args = (x,) if weight is None else (x, weight) if bias is None else (x, weight, bias)
    return _emit("normalize", *args, norm=norm, eps=eps)


def activate(x, activation):
    return _emit("activate", x, activation=activation)


def scale(x, factor):
    return _emit("scale", x, factor=float(factor))


def softcap(x, cap):
    return _emit("softcap", x, cap=cap)


def reshape(x, shape):
    return _emit("reshape", x, shape=_graph().shape(shape))


def transpose(x, axes):
    return _emit("transpose", x, shape=tuple(x.shape[i] for i in axes), axes=axes)


def _axis(x, axis):
    if not -len(x.shape) <= axis < len(x.shape):
        raise ValueError(f"axis {axis} out of range for {x.shape}")
    return axis % len(x.shape)


def softmax(x, axis=-1):
    return _emit("softmax", x, axis=_axis(x, axis))


def sum(x, axis=-1):
    axis = _axis(x, axis)
    return _emit("sum", x, axis=axis, shape=x.shape[:axis] + x.shape[axis + 1:])


def mean(x, axis=-1):
    axis = _axis(x, axis)
    return _emit("mean", x, axis=axis, shape=x.shape[:axis] + x.shape[axis + 1:])


def slice(x, axis, start, stop):
    axis = _axis(x, axis)
    return _emit("slice", x, axis=axis, start=start, stop=stop,
                 shape=x.shape[:axis] + (stop - start,) + x.shape[axis + 1:])


def concat(*xs, axis=0):
    if len(xs) < 2:
        raise ValueError("concat requires at least two tensors")
    x = xs[0]
    axis = _axis(x, axis)
    length = 0
    for part in xs:
        if part.shape[axis] < 0:
            symbols = _graph().symbols
            extents = tuple(v.shape[axis] for v in xs)
            length = symbols.setdefault(extents, -len(symbols) - 1)
            break
        length += part.shape[axis]
    return _emit("concat", *xs, axis=axis, shape=x.shape[:axis] + (length,) + x.shape[axis + 1:])


def causal_mask(x, window=0):
    return _emit("causal_mask", x, window=window)


def sinusoidal(positions, width):
    """Absolute sinusoidal position vectors."""
    return _emit("sinusoidal", positions, shape=positions.shape + (width,), width=width)


def alibi(scores):
    """Add head-dependent linear distance biases to attention scores."""
    return _emit("alibi", scores)


def rope(x, positions, *, theta=10000, fraction=1.0, scaling=None):
    attrs = {"scaling": scaling} if scaling is not None else {}
    return _emit("rope", x, positions, theta=theta, fraction=fraction, **attrs)
