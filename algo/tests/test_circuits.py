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


def test_shared_reader_without_selected_producer(monkeypatch):
    # Layer 3 reads layer 1's KV. The screen picks writers on both sides of layer 1.
    scores = {f"blocks.{i}.attn.hook_z": np.array([[[v]]]) for i, v in enumerate((4, 1, 3, 2))}
    scores["blocks.3.mlp.hook_post"] = np.ones((1, 1))

    def cache(tokens, **kwargs):
        return None, {k: v * tokens[-1] for k, v in scores.items()}

    def patch(model, clean, corrupt, edges, *args, joint):
        assert edges == (Edge(0, 0, 2, 0, "q"), Edge(0, 0, 2, 0, "k"), Edge(0, 0, 2, 0, "v"),
                         Edge(0, 0, 3, 0, "q"), Edge(0, 0, 3, 0, "mlp"),
                         Edge(2, 0, 3, 0, "q"), Edge(2, 0, 3, 0, "mlp"), Edge(3, 0, 3, 0, "mlp"))
        return dict(effect=np.ones((len(edges), 1)), clean_metric=1, corrupt_metric=0)

    model = SimpleNamespace(hook_names=scores.keys, run_with_cache=cache, kv_source=lambda i: 1 if i == 3 else i,
                            layer_parallel_residual=[False] * 4)
    gradients = {k: np.ones_like(v) for k, v in scores.items()}
    monkeypatch.setitem(sys.modules, "tfi", SimpleNamespace(
        metric_gradients=lambda *a, **kw: (0, gradients), patch_edges=patch))
    discover(model, PANEL, heads=3, units=1)


def test_shared_kv_discovery_and_replay(tmp_path):
    tfi = pytest.importorskip("tfi")
    import torch
    from examples.mdl_decoder import decoder
    from indranet.export import save_safetensors
    from indranet_compiler import compiler_path

    source = decoder(32, 16, 4, 24, 4, kv_heads=2, kv_sources={2: 1, 3: 1})
    rng = torch.Generator().manual_seed(51)
    params = {k: torch.randn(*s, generator=rng) * .15 if len(s) == 2 else torch.ones(s)
              for k, s in source.parameters().items()}
    checkpoint, program = tmp_path / "shared.safetensors", tmp_path / "shared.tfi"
    save_safetensors(params, checkpoint)
    source.compile(checkpoint, program, compiler=compiler_path())
    model = tfi.TransformerModel.load_program(str(checkpoint), str(program))
    panel = [dict(clean=[3, 1, 7, 18], corrupt=[3, 5, 7, 18], target=7, other=3)]
    graph, scores = discover(model, panel, heads=16, units=0, top=4)
    # Keep every query head distinct, including siblings that use the same KV head.
    expected = {Edge(l, h, r, i, "q") for l, h, r, i in np.ndindex(4, 4, 4, 4) if l < r}
    expected.update(Edge(0, h, 1, i, port) for h, i in np.ndindex(4, 4) for port in ("k", "v"))
    assert {s["edge"] for s in scores} == expected
    assert len(scores) == len(expected)
    retained = graph.prune(model, panel)
    holdout = retained.evaluate(model, PANEL)
    assert np.isfinite([holdout["restoration"], holdout["damage"]]).all()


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
