"""Screen heads and MLP units, measure direct edges, and prune by joint replay."""

import argparse
import json
from dataclasses import dataclass
from operator import index
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Edge(NamedTuple):
    writer_layer: int
    writer_head: int
    reader_layer: int
    reader: int
    port: str

    @property
    def source(self):
        return f"L{self.writer_layer}H{self.writer_head}"

    @property
    def destination(self):
        kind = "M" if self.port == "mlp" else "H"
        return f"L{self.reader_layer}{kind}{self.reader}"


def _panel(examples):
    rows = []
    for example in examples:
        clean, corrupt = example["clean"], example["corrupt"]
        pos = index(example.get("pos", -1))
        if len(clean) != len(corrupt) or not -len(clean) <= pos < len(clean):
            raise ValueError("expected aligned prompts and a valid predictor position")
        end = pos % len(clean) + 1
        rows.append((clean[:end], corrupt[:end], index(example["target"]), index(example.get("other", -1))))
    if not rows:
        raise ValueError("empty circuit panel")
    return rows


def _candidates(model, panel, heads, units):
    """Rank nodes by mean absolute first-order effect. The edges are measured separately."""
    import tfi

    if heads < 1 or units < 0:
        raise ValueError("expected positive heads and nonnegative units")
    names = [n for n in model.hook_names() if n.endswith("attn.hook_z") or (units and n.endswith("mlp.hook_post"))]
    scores = {}
    for clean, corrupt, target, other in panel:
        _, good = model.run_with_cache(clean, names=names, last_only=True)
        _, bad = model.run_with_cache(corrupt, names=names, last_only=True)
        _, gradients = tfi.metric_gradients(model, corrupt, -1, target, other, names=names)
        for name in names:
            product = (good[name] - bad[name]) * gradients[name]
            axes = (0, 2) if product.ndim == 3 else 0
            scores[name] = scores.get(name, 0.) + np.abs(product.sum(axis=axes, dtype=np.float64))
        del good, bad, gradients
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("non-finite node attribution")

    def best(suffix, count):
        choices = []
        for name, values in scores.items():
            if name.endswith(suffix):
                layer = int(name.split(".")[1])
                # A global top k cannot contain a node outside its own layer's top k.
                for i in np.argsort(-values, kind="stable")[:count]:
                    choices.append((-values[i], layer, int(i)))
        return [(layer, i) for _, layer, i in sorted(choices)[:count]]

    selected = best("attn.hook_z", heads)
    neurons = best("mlp.hook_post", units)
    # Edge replay keeps only the named query head's output. Redirecting a
    # shared reader's K/V to its producer would measure a different head.
    layers = {layer for layer, _ in selected}
    ports = {r: ("q", "k", "v") if model.kv_source(r) == r else ("q",) for r in layers}
    parallel = model.layer_parallel_residual
    edges = []
    for l, h in selected:
        for r, i in selected:
            if l < r:
                edges.extend(Edge(l, h, r, i, port) for port in ports[r])
        for r, i in neurons:
            if l < r or (l == r and not parallel[l]):
                edges.append(Edge(l, h, r, i, "mlp"))
    return edges


def _measure(model, panel, edges, *, joint, reverse=False):
    import tfi

    effects, gaps = [], []
    for clean, corrupt, target, other in panel:
        if reverse:
            clean, corrupt = corrupt, clean
        result = tfi.patch_edges(model, clean, corrupt, edges, -1, target, other, joint=joint)
        effects.append(result["effect"][:, 0])
        gaps.append(result["clean_metric"] - result["corrupt_metric"])
    values = np.asarray(effects, dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(gaps).all():
        raise ValueError("non-finite edge measurement")
    return values, np.asarray(gaps)


def _joint(model, panel, edges):
    # The reverse experiment exchanges the prompts and keeps the scoring direction.
    restoration, gaps = _measure(model, panel, edges, joint=True)
    reverse, _ = _measure(model, panel, edges, joint=True, reverse=True)
    return np.stack([restoration[:, 0], -reverse[:, 0]]), gaps


def _summary(values, gaps):
    size = np.abs(gaps).sum()

    def fidelity(x):
        return float(1 - np.abs(gaps - x).sum() / size) if size else None

    return dict(gaps=gaps.tolist(), restoration=values[0].tolist(), damage=values[1].tolist(),
                restoration_fidelity=fidelity(values[0]), damage_fidelity=fidelity(values[1]))


@dataclass(frozen=True)
class Circuit:
    """Fixed directed edges, strongest first. A head index always identifies a query head."""
    edges: tuple

    def __post_init__(self):
        edges = tuple(Edge(*e) for e in self.edges)
        if len(set(edges)) != len(edges):
            raise ValueError("duplicate circuit edge")
        for l, h, r, i, port in edges:
            if port not in ("q", "k", "v", "mlp") or min(map(index, (l, h, r, i))) < 0:
                raise ValueError("invalid circuit edge")
            if l > r or (l == r and port != "mlp"):
                raise ValueError("reader must run after writer")
        object.__setattr__(self, "edges", edges)

    @property
    def nodes(self):
        return sorted({name for e in self.edges for name in (e.source, e.destination)})

    def compare(self, other):
        """Compare port-specific topology for two tasks on the same model."""
        a, b = set(self.edges), set(other.edges)
        return dict(shared=sorted(a & b), only_here=sorted(a - b), only_there=sorted(b - a),
                    jaccard=len(a & b) / len(a | b) if a or b else None)

    def dot(self):
        lines = ['digraph circuit {']
        for e in self.edges:
            lines.append(f'  "{e.source}" -> "{e.destination}" [label="{e.port}"];')
        return "\n".join(lines + ["}", ""])

    def evaluate(self, model, examples):
        """Measure restoration and reverse damage jointly with the edge list fixed."""
        if not self.edges:
            raise ValueError("expected a nonempty circuit")
        return _summary(*_joint(model, _panel(examples), self.edges))

    def prune(self, model, examples, retain=0.95):
        """Try dropping weaker edges first. Bound the L1 change against the original joint
        effects in each direction, including prompt-level sign changes and interactions.
        """
        if not 0 < retain <= 1 or not self.edges:
            raise ValueError("expected a nonempty circuit and retain in (0, 1]")
        panel = _panel(examples)
        reference, _ = _joint(model, panel, self.edges)
        budget = (1 - retain) * np.abs(reference).sum(axis=1)
        kept = list(self.edges)
        for edge in reversed(self.edges):
            if len(kept) == 1:
                break
            candidate = [e for e in kept if e != edge]
            measured, _ = _joint(model, panel, candidate)
            if np.all(np.abs(measured - reference).sum(axis=1) <= budget):
                kept = candidate
        return Circuit(tuple(kept))


def discover(model, examples, *, heads=4, units=4, top=8, candidates=None):
    """Return the strongest measured edges and the complete signed screen in rank order.

    Use candidates to supply an explicit search space. The default screens heads and
    units by attribution and enumerates their valid direct edges.
    """
    panel = _panel(examples)
    if index(top) <= 0:
        raise ValueError("top must be positive")
    if candidates is None:
        candidates = _candidates(model, panel, index(heads), index(units))
    edges = Circuit(tuple(candidates)).edges
    if not edges:
        raise ValueError("no eligible edges. Increase the head or unit budget or supply candidates")
    effects, _ = _measure(model, panel, edges, joint=False)
    magnitude = np.abs(effects).mean(axis=0)
    order = sorted(range(len(edges)), key=lambda j: (-magnitude[j], edges[j]))
    scores = [dict(edge=edges[j], mean_abs=float(magnitude[j]), effects=effects[:, j].tolist()) for j in order]
    selected = [row["edge"] for row in scores[:top] if row["mean_abs"] > 0]
    if not selected:
        raise ValueError("no measured edge changed the metric")
    return Circuit(tuple(selected)), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path, help="JSONL rows with clean, corrupt, target and optional other, pos")
    parser.add_argument("--holdout", type=Path, help="separate JSONL panel scored after pruning")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--units", type=int, default=4)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--retain", type=float, default=0.95)
    parser.add_argument("--dot", type=Path)
    parser.add_argument("--device", choices=["cpu", "gpu", "both"], default="both")
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()

    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    import tfi
    tfi.set_device(args.device)
    model = tfi.TransformerModel.load(str(args.model), fp16=args.fp16)
    panel = read(args.panel)
    original, scores = discover(model, panel, heads=args.heads, units=args.units, top=args.top)
    graph = original.prune(model, panel, args.retain)
    result = dict(nodes=graph.nodes, edges=graph.edges, ranked=scores, before=original.evaluate(model, panel),
                  after=graph.evaluate(model, panel), initial_edges=original.edges, retain=args.retain)
    if args.holdout:
        result["holdout"] = graph.evaluate(model, read(args.holdout))
    if args.dot:
        args.dot.write_text(graph.dot())
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
