"""Describe a model with Python functions, then run it without Python tracing.

A model definition returns a tensor, a mapping of outputs, or a pair of
(output mapping, state updates). Static Python loops expand at definition
time. Use cond and scan for data-dependent control flow.
"""
from __future__ import annotations

import json
import os
import subprocess
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _tfi
from ._tfi import BoundProgram, verify_program


@dataclass(frozen=True)
class Program:
    """Portable model description. Parameters and interventions stay external."""

    text: str

    def save(self, path):
        Path(path).write_text(self.text, encoding="utf-8")

    def compile(self, checkpoint, output, *, compiler=None, dump_mlir=False):
        """Check parameter shapes and use the optional offline MLIR compiler."""
        tool = compiler or os.environ.get("TFI_COMPILER", "tfi_compile")
        with TemporaryDirectory() as directory:
            source = Path(directory) / "model.json"
            self.save(source)
            cmd = [tool, checkpoint, "--graph", source, "-o", output]
            if dump_mlir:
                cmd.append("--dump-mlir")
            subprocess.run(cmd, check=True)
        return Program(Path(output).read_text(encoding="utf-8"))

    def lower(self):
        """Schedule MDL forward and reverse operations locally, without the offline compiler."""
        return Program(_tfi.lower_program(self.text))

    def bind(self, checkpoint=None, *, weights=None, fp16=False, explicit=False):
        """Bind a checkpoint to its decoder or named tensor interface.

        explicit=True keeps named inputs, explicit state and parameter gradients
        even for a recognized decoder. In-memory weights always use this interface.
        """
        if checkpoint is None:
            return BoundProgram.from_json(self.text, weights, fp16=fp16)
        if weights is not None:
            raise ValueError("supply either checkpoint or weights")
        return _tfi.bind_program(str(checkpoint), self.text, fp16=fp16, explicit=explicit)


def decoder(checkpoint):
    """Import an embedded MDL graph or the checkpoint's specialized decoder."""
    return Program(_tfi.decoder_program(str(checkpoint)))


def load(checkpoint, program=None, *, fp16=False):
    """Bind the supplied program or the checkpoint's own model description."""
    text = None if program is None else Path(program).read_text(encoding="utf-8")
    return _tfi.bind_program(str(checkpoint), text, fp16=fp16)


_current = ContextVar("tfi.mdl", default=None)


def _graph():
    graph = _current.get()
    if graph is None:
        raise RuntimeError("define tensors inside an @mdl.model function")
    return graph


class _Graph:
    def __init__(self, parent=None):
        self.values = []
        self.parameters = {}
        self.symbols = {} if parent is None else parent.symbols.copy()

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
            outputs = {"output": outputs}

        # Parameters dominate every operation, even when a helper declares
        # weights between two projections of the same activation.
        ids = sorted(range(len(self.values)), key=lambda i: self.values[i]["op"] != "param")
        index = {old: new for new, old in enumerate(ids)}
        values = [dict(self.values[i], inputs=[index[j] for j in self.values[i]["inputs"]]) for i in ids]

        def references(items):
            if not isinstance(items, dict) or not all(isinstance(k, str) for k in items):
                raise TypeError("expected a dictionary of string names and tensors")
            return {key: index[self.ref(value)] for key, value in items.items()}

        return dict(format="tfi.program", version=2, values=values, outputs=references(outputs),
                    state=references(updates))

    def ref(self, tensor):
        if not isinstance(tensor, Tensor) or tensor._owner is not self:
            raise TypeError("expected a tensor in this graph, pass captures explicitly to scan or cond")
        return tensor._id


def model(fn):
    """Turn a Python model definition into a factory for verified programs."""
    @wraps(fn)
    def build(*args, **kwargs):
        graph = _Graph()
        token = _current.set(graph)
        try:
            root = graph.result(fn(*args, **kwargs))
        finally:
            _current.reset(token)
        text = json.dumps(root, allow_nan=False, separators=(",", ":"))
        verify_program(text)
        return Program(text)

    return build


@dataclass(frozen=True, eq=False)
class Tensor:
    """A symbolic result. Shapes are tuples with negative IDs for dynamic axes."""

    _owner: _Graph
    _id: int
    shape: tuple
    dtype: str

    def named(self, name):
        """Expose this result to native captures and edits at its definition."""
        node = self._owner.values[_graph().ref(self)]
        if not isinstance(name, str) or not name:
            raise ValueError("a named result needs a nonempty string")
        if node["name"] and node["name"] != name:
            raise ValueError("use identity to create another named result")
        node["name"] = name
        return self

    def __bool__(self):
        raise TypeError("symbolic data cannot drive Python control flow, use mdl.cond or mdl.select")

    def __eq__(self, other):
        raise TypeError("symbolic tensors do not support Python equality")

    def __add__(self, other):
        return _binary("add", self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return _binary("subtract", self, other)

    def __rsub__(self, other):
        return _binary("subtract", other, self)

    def __mul__(self, other):
        return scale(self, other) if isinstance(other, Real) else _binary("multiply", self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return _binary("divide", self, other)

    def __rtruediv__(self, other):
        return _binary("divide", other, self)

    def __neg__(self):
        return scale(self, -1)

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


def constant(value):
    return _emit("constant", shape=(), value=float(value))


def _broadcast(a, b):
    a, b = sorted((a, b), key=len)
    return tuple(j if i == 1 else i for i, j in zip((1,) * (len(b) - len(a)) + a, b))


def _binary(op, a, b):
    if isinstance(a, Real):
        a = constant(a)
    if isinstance(b, Real):
        b = constant(b)
    return _emit(op, a, b, shape=_broadcast(a.shape, b.shape))


def identity(x):
    return _emit("identity", x)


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


def _reduce(op, x, axis, keepdims):
    axis = _axis(x, axis)
    shape = x.shape[:axis] + ((1,) if keepdims else ()) + x.shape[axis + 1:]
    return _emit(op, x, axis=axis, keepdims=keepdims, shape=shape)


def sum(x, axis, keepdims=False):
    return _reduce("sum", x, axis, keepdims)


def mean(x, axis, keepdims=False):
    return _reduce("mean", x, axis, keepdims)


def softmax(x, axis=-1):
    return _emit("softmax", x, axis=_axis(x, axis))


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


def rope(x, positions, *, theta=10000, fraction=1.0):
    return _emit("rope", x, positions, theta=theta, fraction=fraction)


def select(predicate, yes, no):
    return _emit("select", predicate, yes, no, shape=yes.shape)


def _body(fn, args):
    graph = _Graph(_graph())
    token = _current.set(graph)
    try:
        result = fn(*(input(f"arg{i}", shape, dtype) for i, (shape, dtype) in enumerate(args)))
        graph.ref(result)
        return graph.result(result), result.shape
    finally:
        _current.reset(token)


def cond(predicate, then_fn, else_fn, *captures):
    """Evaluate one branch at runtime. Both must return the same type and shape."""
    args = [(x.shape, x.dtype) for x in captures]
    yes, shape = _body(then_fn, args)
    no, _ = _body(else_fn, args)
    return _emit("cond", predicate, *captures, shape=shape, **{"then": yes, "else": no})


def scan(sequence, initial, step, *captures):
    """Stack step(element, previous, *captures) over the leading sequence axis."""
    args = [(sequence.shape[1:], sequence.dtype), (initial.shape, initial.dtype)]
    body, _ = _body(step, args + [(x.shape, x.dtype) for x in captures])
    return _emit("scan", sequence, initial, *captures, body=body, shape=sequence.shape[:1] + initial.shape)


def last(sequence):
    return _emit("last", sequence, shape=sequence.shape[1:])
