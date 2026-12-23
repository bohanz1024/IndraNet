"""Graph selection, joint effect budgets and an independent evaluation panel."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from algo.circuits import Circuit, Edge, discover

A = Edge(0, 1, 1, 0, "v")
B = Edge(0, 1, 1, 2, "k")
C = Edge(0, 1, 0, 3, "mlp")
PANEL = [dict(clean=[0, 1, 7], corrupt=[0, 2, 8], target=4, pos=-2)]


def test_graph_roundtrip_and_comparison():
    graph = Circuit((A, B, C))
    assert graph.nodes == ["L0H1", "L0M3", "L1H0", "L1H2"]
    assert Circuit(json.loads(json.dumps(graph.edges))) == graph
    assert '"L0H1" -> "L1H2" [label="k"]' in graph.dot()
    other = Circuit([A, B._replace(port="q")])
    comparison = graph.compare(other)
    assert comparison["shared"] == [A]
    assert comparison["jaccard"] == 0.25
    for edges in ([A, A], [A._replace(port="z")], [A._replace(reader=-1)], [A._replace(reader_layer=0)]):
        with pytest.raises(ValueError):
            Circuit(edges)


def test_joint_pruning_and_reverse_damage(monkeypatch):
    # C is small in isolation but essential in reverse. B is redundant once A is present.
    def patch(model, clean, corrupt, edges, pos, target, other, joint):
        assert len(clean) == len(corrupt) == 2 and pos == -1 and target == 4
        reverse = clean[-1] == 2
        sign = -1 if reverse else 1
        if joint:
            effect = [sign * ((6 if A in edges else 0) + (3 if reverse and C in edges else 0))]
        else:
            effect = [{A: 6, B: -2, C: 1}[e] for e in edges]
        return dict(effect=np.array(effect)[:, None], clean_metric=10 * sign, corrupt_metric=0)

    monkeypatch.setitem(sys.modules, "tfi", SimpleNamespace(patch_edges=patch))
    graph, scores = discover(None, PANEL, candidates=[C, B, A])
    assert graph.edges == (A, B, C) and scores[1]["effects"] == [-2]
    pruned = graph.prune(None, PANEL)
    assert pruned.edges == (A, C)
    result = pruned.evaluate(None, PANEL)
    assert result["restoration_fidelity"] == pytest.approx(0.6)
    assert result["damage_fidelity"] == pytest.approx(0.9)
    assert graph.edges == (A, B, C)


def test_pruning_compares_to_original(monkeypatch):
    def patch(model, clean, corrupt, edges, pos, target, other, joint):
        value = sum({A: 92, B: 4, C: 4}[e] for e in edges)
        return dict(effect=np.array([[value]]), clean_metric=0, corrupt_metric=0)

    monkeypatch.setitem(sys.modules, "tfi", SimpleNamespace(patch_edges=patch))
    graph = Circuit([A, B, C])
    assert graph.prune(None, PANEL, retain=.95).edges == (A, B)
    assert graph.evaluate(None, PANEL)["restoration_fidelity"] is None
    with pytest.raises(ValueError, match="retain"):
        graph.prune(None, PANEL, 1.2)
    for panel in ([], [dict(clean=[], corrupt=[], target=0)], [dict(PANEL[0], pos=-4)]):
        with pytest.raises(ValueError):
            graph.evaluate(None, panel)
