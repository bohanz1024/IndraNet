"""MDL programs checked against independent PyTorch computations and the fast decoder."""
import json
import subprocess

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from indranet import DecoderLM, ModelConfig
from indranet.export import export_model, save_safetensors


@pytest.fixture(scope="module")
def mdl(tfi):
    from tfi import mdl
    return mdl


def recurrent(mdl):
    @mdl.model
    def build():
        x = mdl.input("x", ("steps", 4))
        h = mdl.state("h", (4,))
        flag = mdl.input("flag", (), "i64")
        gate = mdl.linear(x, mdl.parameter("gate", (4, 4)))
        up = mdl.linear(x, mdl.parameter("up", (4, 4)))
        activated = mdl.activate(gate, "silu").named("activated")
        u = (activated * up).named("product")
        w = mdl.parameter("recurrent", (4, 4))

        def step(item, carry, weight):
            return mdl.activate(item + mdl.linear(carry, weight), "tanh")

        ys = mdl.scan(u, h, step, w).named("trajectory")
        out = mdl.cond(flag, lambda y: y + 0.25, lambda y: -y, ys)
        return {"y": mdl.identity(out)}, {"h": mdl.last(ys)}

    return build()


def as_numpy(x):
    return x.detach().cpu().numpy()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("flag", [0, 1])
def test_recurrent(mdl, flag):
    torch.manual_seed(17)
    weights = {name: (torch.randn(4, 4) / 3).requires_grad_() for name in ("gate", "up", "recurrent")}
    model = recurrent(mdl).bind(weights={k: as_numpy(v) for k, v in weights.items()})
    x = torch.randn(6, 4, requires_grad=True)
    h = torch.randn(4, requires_grad=True)
    inputs = {"x": as_numpy(x), "flag": np.array(flag, dtype=np.int64)}
    state = {"h": as_numpy(h).copy()}
    seed = torch.randn_like(x)
    activated = F.silu(F.linear(x, weights["gate"]))
    u = activated * F.linear(x, weights["up"])
    carry, history = h, []
    for item in u:
        carry = torch.tanh(item + F.linear(carry, weights["recurrent"]))
        history.append(carry)
    trajectory = torch.stack(history)
    y = trajectory + .25 if flag else -trajectory
    for v in activated, u, trajectory:
        v.retain_grad()
    y.backward(seed)

    outputs, updated, captures = model.forward(inputs, state, names=None)
    close(outputs["y"], as_numpy(y))
    close(updated["h"], as_numpy(carry))
    close(captures["activated"], as_numpy(activated))
    close(captures["trajectory"], as_numpy(trajectory))
    grads = model.gradients(inputs, {"y": as_numpy(seed)}, state)
    for key, t in dict(weights, x=x, h=h, activated=activated, product=u, trajectory=trajectory).items():
        close(grads[key], as_numpy(t.grad))

    # Continue from the first call's state and reuse the same model with an edit.
    _, prefix, _ = model.forward(dict(inputs, x=inputs["x"][:2]), state)
    suffix, _, _ = model.forward(dict(inputs, x=inputs["x"][2:]), prefix)
    close(suffix["y"], as_numpy(y[2:]))
    _, _, edited = model.forward(inputs, state, hooks={"activated": lambda a, name: a * 0}, names=["product"])
    np.testing.assert_array_equal(edited["product"], 0)
    np.testing.assert_array_equal(state["h"], as_numpy(h))
    close(model.forward(inputs, state)[0]["y"], as_numpy(y))


def test_composed_decoder(tfi, tmp_path):
    from examples.mdl_decoder import decoder
    torch.manual_seed(41)
    ref = DecoderLM(ModelConfig(vocab_size=19, d_model=8, n_heads=2, d_mlp=16, n_layers=2,
                                tie_embeddings=True, max_seq_len=32)).eval()
    path = tmp_path / "decoder.safetensors"
    export_model(ref, path)
    graph = decoder(19, 8, 2, 16, 2).bind(path, explicit=True)
    fast = tfi.TransformerModel.load(str(path))
    tokens = [3, 1, 7, 1, 1, 18]
    inputs = {"tokens": np.array(tokens, dtype=np.int64), "positions": np.arange(len(tokens), dtype=np.int64)}
    empty = {f"blocks.{i}.attn.{key}": np.empty((2, 0, 4), dtype=np.float32) for i in range(2) for key in "kv"}
    out, state, cache = graph.forward(inputs, empty, names=None)
    expected, activations = fast.run_with_cache(tokens)
    close(out["logits"], expected)
    assert set(cache) == set(graph.hook_names())
    for name in cache.keys() - empty.keys():
        close(cache[name], activations[name])
    for name, kv in state.items():
        close(kv, activations[name.replace("attn.", "attn.hook_")])
    # Suffix scores use absolute positions and right-aligned causal masking.
    _, previous, _ = graph.forward({k: x[:4] for k, x in inputs.items()}, empty)
    suffix, updated, _ = graph.forward({k: x[4:] for k, x in inputs.items()}, previous)
    close(suffix["logits"], expected[4:])
    for name in state:
        close(updated[name], state[name])
        close(previous[name], state[name][:, :4])
    site = "blocks.0.attn.hook_pattern"
    edits = {site: tfi.Intervention.mask([(3, 6, 0, 2)], heads=[1])}
    masked, _, cache = graph.forward(inputs, empty, hooks=edits, names=[site])
    np.testing.assert_array_equal(cache[site][1, 3:, :2], 0)
    close(masked["logits"], fast.forward(tokens, hooks=edits))
    close(tfi.mdl.decoder(path).bind(path).forward(tokens), expected)
    # Repeated token IDs and tied embeddings must accumulate both gradient paths.
    logits = ref(torch.tensor([tokens])).logits[0]
    seed = torch.randn_like(logits)
    logits.backward(seed)
    grads = graph.gradients(inputs, {"logits": as_numpy(seed)}, empty)
    for name, p in ref.named_parameters():
        close(grads[name], as_numpy(p.grad))


def test_unscaled_rmsnorm(mdl):
    @mdl.model
    def norm(mode):
        return mdl.normalize(mdl.input("x", ("rows", 5)), norm=mode, eps=1e-6)

    model = norm("rmsnorm").bind()
    x = torch.randn(4, 5, requires_grad=True)
    seed = torch.randn_like(x)
    ref = x * torch.rsqrt((x ** 2).mean(-1, keepdim=True) + 1e-6)
    ref.backward(seed)
    inputs = {"x": as_numpy(x)}
    close(model.forward(inputs)[0]["output"], as_numpy(ref))
    close(model.gradients(inputs, {"output": as_numpy(seed)})["x"], as_numpy(x.grad))
    with pytest.raises(ValueError, match="normalization"):
        norm("layernorm")


def test_graph_errors(mdl, tfi):
    @mdl.model
    def invalid():
        x = mdl.input("x", ("t", 4))
        if x:
            return x

    with pytest.raises(TypeError, match="symbolic data"):
        invalid()
    with pytest.raises(TypeError, match="equality"):
        mdl.model(lambda: mdl.input("flag", (), "i64") == 1)()
    with pytest.raises(ValueError, match="broadcast"):
        mdl.model(lambda: mdl.input("x", (3,)) + mdl.input("y", (4,)))()
    with pytest.raises(TypeError, match="captures"):
        @mdl.model
        def implicit_capture():
            x = mdl.input("x", (2, 4))
            h = mdl.input("h", (4,))
            return mdl.scan(x, h, lambda a, b: a + b + h)
        implicit_capture()
    with pytest.raises(ValueError, match="state"):
        mdl.model(lambda: mdl.state("forgotten", (4,)))()
    graph = recurrent(mdl)
    broken = json.loads(graph.text)
    broken["values"][-1]["inputs"] = [len(broken["values"])]
    with pytest.raises(ValueError, match="preceding"):
        mdl.BoundProgram.from_json(json.dumps(broken))
    with pytest.raises(ValueError, match="missing"):
        graph.bind()
    model = mdl.model(lambda: mdl.input("a", ("t", 2)) + mdl.input("b", ("t", 2)))().bind()
    a = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        model.forward({"a": a, "b": np.zeros((3, 2), dtype=np.float32)})
    with pytest.raises(ValueError, match="shape|seed|gradient"):
        model.gradients({"a": a, "b": a}, {"output": a.ravel()})


def test_embedded_schema(mdl, tfi, tmp_path):
    from indranet_hf import tensors
    path = tmp_path / "weights.safetensors"
    graph = recurrent(mdl)
    tensors.write(path, {}, {"tfi_program": graph.text, "config": "{}"})
    with pytest.raises(ValueError, match="both"):
        mdl.BoundProgram.load(str(path))
    with pytest.raises(ValueError, match="both"):
        tfi.TransformerModel.load(str(path))
    tensors.write(path, {}, {"tfi_program": graph.text})
    with pytest.raises(ValueError, match="missing"):
        mdl.decoder(path)
    tensors.write(path, {}, {})
    with pytest.raises(ValueError, match="no embedded"):
        mdl.BoundProgram.load(str(path))


def test_offline_program_mdl(mdl, tfi, compiler, tmp_path, capfd):
    checkpoint, path = tmp_path / "weights.safetensors", tmp_path / "rnn.tfi"
    weights = {key: torch.eye(4) for key in ("gate", "up", "recurrent")}
    save_safetensors(weights, checkpoint)
    program = recurrent(mdl)
    compiled = program.compile(checkpoint, path, compiler=compiler, dump_mlir=True)
    dump = capfd.readouterr().err
    assert "tfi.project_group" in dump and "tfi.glu" in dump and "tfi.view" in dump
    assert all("tfi." + op in dump for op in ("seed", "vjp", "accumulate"))
    assert "trajectory" not in dump
    scheduled = json.loads(compiled.text)
    assert scheduled == json.loads(program.lower().text)
    fields = {"format", "values", "outputs", "state"}
    for graph, keys in ((json.loads(program.text), fields), (scheduled, fields | {"schedule", "reverse"})):
        assert set(graph) == keys
        for value in graph["values"]:
            if value["op"] in ("scan", "cond"):
                for region in value["attrs"].values():
                    assert set(region) == keys
    choices = scheduled["schedule"]
    assert "glu" in choices["kernels"] and "view" in choices["kernels"]
    scan = next(v for v in scheduled["values"] if v["op"] == "scan")
    assert scan["attrs"]["body"]["reverse"]["steps"]
    assert "last_vjp" not in {step["op"] for step in scheduled["reverse"]["steps"]}  # state update only
    inputs = {"x": np.arange(20, dtype=np.float32).reshape(5, 4) / 9, "flag": np.array(1, dtype=np.int64)}
    state = {"h": np.ones(4, dtype=np.float32)}
    native = program.bind(checkpoint)
    from_disk = mdl.load(checkpoint, path)
    assert isinstance(from_disk, mdl.BoundProgram)
    for hooks in ({}, {"activated": lambda x, name: x - 1}):
        for names in ([], None):
            result = from_disk.forward(inputs, state, hooks=hooks, names=names)
            reference = native.forward(inputs, state, hooks=hooks, names=names)
            for actual, expected in zip(result, reference):
                assert actual.keys() == expected.keys()
                for name in expected:
                    np.testing.assert_array_equal(actual[name], expected[name])
        seeds = {"y": np.ones_like(inputs["x"])}
        expected = native.gradients(inputs, seeds, state, hooks=hooks)
        actual = from_disk.gradients(inputs, seeds, state, hooks=hooks)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
    choices["last_use"][0] = 0
    with pytest.raises(ValueError, match="last use"):
        mdl.verify_program(json.dumps(scheduled))
    save_safetensors({"gate": torch.eye(2)}, checkpoint)
    with pytest.raises(subprocess.CalledProcessError):
        program.compile(checkpoint, path, compiler=compiler)
    assert path.read_text() == compiled.text


def test_verify_reverse(mdl):
    program = recurrent(mdl).lower()
    for key, change in (("id", -1), ("op", "add_vjp"), ("targets", []), ("reads", [])):
        data = json.loads(program.text)
        linear = next(s for s in data["reverse"]["steps"] if s["op"] == "linear_vjp")
        linear[key] = change
        with pytest.raises(ValueError, match="reverse"):
            mdl.verify_program(json.dumps(data))
    data = json.loads(program.text)
    data["reverse"]["last_use"][0] += 1
    with pytest.raises(ValueError, match="reverse"):
        mdl.verify_program(json.dumps(data))
    data = json.loads(program.text)
    cond = next(v for v in data["values"] if v["op"] == "cond")
    cond["attrs"]["else"]["reverse"]["steps"].clear()
    with pytest.raises(ValueError, match="reverse"):
        mdl.verify_program(json.dumps(data))


def test_program_layout(mdl):
    source = recurrent(mdl)
    graphs = [json.loads(program.text) for program in (source, source.lower())]
    scans = [next(v["attrs"] for v in graph["values"] if v["op"] == "scan") for graph in graphs]
    scans[0]["body"], scans[1]["body"] = scans[1]["body"], scans[0]["body"]
    for graph in graphs:
        with pytest.raises(ValueError, match="field"):
            mdl.verify_program(json.dumps(graph))


def test_repeated_edges_and_seeds(mdl, compiler, tmp_path):
    @mdl.model
    def square():
        x = mdl.input("x", ("n",))
        y = (x * x).named("square")
        return {"y": y, "alias": y, "z": y + y}

    path = tmp_path / "empty.safetensors"
    save_safetensors({}, path)
    program = square().compile(path, tmp_path / "square.tfi", compiler=compiler)
    model = program.bind(path)
    x = np.arange(1, 5, dtype=np.float32)
    calls = []
    seeds = {"y": x, "alias": x * 2, "z": x * 3}
    actual = model.gradients({"x": x}, seeds, hooks={"square": lambda a, key: calls.append(key)})
    assert calls == ["square"]
    np.testing.assert_array_equal(actual["square"], 9 * x)
    np.testing.assert_array_equal(actual["x"], 18 * x * x)


def test_compiled_decoder_regions(mdl, tfi, compiler, tmp_path, capfd):
    from examples.mdl_decoder import decoder
    torch.manual_seed(50)
    ref = DecoderLM(ModelConfig(vocab_size=32, d_model=16, n_heads=4, d_mlp=24, n_layers=2,
                                tie_embeddings=True, max_seq_len=32))
    checkpoint, path = tmp_path / "decoder.safetensors", tmp_path / "decoder.tfi"
    export_model(ref, checkpoint)
    source = decoder(32, 16, 4, 24, 2)
    compiled = source.compile(checkpoint, path, compiler=compiler, dump_mlir=True)
    dump = capfd.readouterr().err
    assert "tfi.transformer" in dump and "hook_" not in dump
    direct = tfi.TransformerModel.load(str(checkpoint))
    model = compiled.bind(checkpoint)
    assert isinstance(model, tfi.TransformerModel)
    assert json.loads(compiled.text) == json.loads(source.lower().text)
    assert not model.has_per_layer_inputs() and model.kv_source(1) == 1
    tokens, corrupt = [1, 7, 7, 2, 1], [1, 5, 7, 2, 1]
    expected, cache = direct.run_with_cache(tokens)
    actual, acts = model.run_with_cache(tokens)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(source.bind(checkpoint).forward(tokens), expected)
    np.testing.assert_array_equal(tfi.TransformerModel.load_program(str(checkpoint), str(path)).forward(tokens), expected)
    for field in ("schedule", "reverse"):
        incomplete = json.loads(compiled.text)
        del incomplete[field]
        with pytest.raises(ValueError, match="field"):
            mdl.Program(json.dumps(incomplete)).bind(checkpoint)
    assert acts.keys() == cache.keys()
    for key in cache:
        np.testing.assert_array_equal(acts[key], cache[key])
    kv = tfi.KVCache()
    model.forward_cached(tokens[:3], kv)
    close(model.forward_cached(tokens[3:], kv), expected[3:])
    close(kv.keys(1), cache["blocks.1.attn.hook_k"])
    edit = {"blocks.0.attn.hook_pattern": tfi.Intervention.mask([(3, 5, 0, 2)], heads=[1])}
    close(model.forward(tokens, hooks=edit), direct.forward(tokens, hooks=edit))
    for method in ("exact", "attribution"):
        def effects(m):
            return tfi.patch(m, tokens, corrupt, "heads", pos=-1, target=7, other=5, method=method)["effect"]
        np.testing.assert_array_equal(effects(model), effects(direct))

    # Changing the binding while preserving valid types and a valid graph must fail.
    data = json.loads(compiled.text)
    layers = data["transformer"]["layers"]
    layers[1]["query"] = layers[0]["query"]
    with pytest.raises(ValueError, match="transformer"):
        mdl.Program(json.dumps(data)).bind(checkpoint)
    # A graph that needs another observation or has different math stays runnable.
    for field in ("name", "eps"):
        data = json.loads(source.text)
        first = next(v for v in data["values"] if v["op"] == "normalize")
        if field == "name":
            first["name"] = "custom_intermediate"
        else:
            first["attrs"]["eps"] = 0.001
        changed = mdl.Program(json.dumps(data))
        result = changed.compile(checkpoint, path, compiler=compiler)
        assert "transformer" not in json.loads(result.text)
        generic = result.bind(checkpoint)
        assert isinstance(generic, mdl.BoundProgram)
        args = {"tokens": np.array(tokens), "positions": np.arange(len(tokens))}
        out, _, captures = generic.forward(args, generic.initial_state(), names=None)
        close(out["logits"], changed.bind(checkpoint).forward(args, generic.initial_state())[0]["logits"])
        if field == "name":
            assert "custom_intermediate" in captures
        with pytest.raises(ValueError, match="transformer regions"):
            tfi.TransformerModel.load_program(str(checkpoint), str(path))


def test_grouped_decoder_with_separate_readout(tfi, compiler, tmp_path):
    from examples.mdl_decoder import decoder
    torch.manual_seed(51)
    checkpoint = tmp_path / "grouped.safetensors"
    cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2, d_head=8, d_mlp=24, n_layers=2,
                      tie_embeddings=False, qk_norm=True, rope_theta=1e6, norm_eps=1e-6)
    ref = DecoderLM(cfg).eval()
    export_model(ref, checkpoint)
    source = decoder(32, 16, 4, 24, 2, kv_heads=2, head_dim=8, qk_norm=True,
                     theta=1e6, eps=1e-6, tie_embeddings=False)
    compiled = source.compile(checkpoint, tmp_path / "grouped.tfi", compiler=compiler)
    model = compiled.bind(checkpoint)
    assert isinstance(model, tfi.TransformerModel)
    tokens = [3, 1, 7, 1, 1, 18]
    logits = model.forward(tokens)
    close(logits, as_numpy(ref(torch.tensor([tokens]))[0][0]))
    np.testing.assert_array_equal(logits, tfi.TransformerModel.load(str(checkpoint)).forward(tokens))
    kv = tfi.KVCache()
    model.forward_cached(tokens[:3], kv)
    close(model.forward_cached(tokens[3:], kv), logits[3:])
    assert kv.keys(0).shape == (2, len(tokens), 8)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_shared_kv_without_side_inputs(tfi, compiler, tmp_path, metal_device_available, device):
    from examples.mdl_decoder import decoder
    if device == "gpu" and not metal_device_available:
        pytest.skip("needs a Metal device")
    # The first reader precedes another writer. The last reader skips that writer.
    source = decoder(32, 16, 4, 24, 5, kv_heads=2, head_dim=8, qk_norm=True, kv_sources={2: 0, 4: 1})
    torch.manual_seed(51)
    params = {v["name"]: torch.randn(*v["shape"]) * 0.15 if len(v["shape"]) == 2 else torch.ones(*v["shape"])
              for v in json.loads(source.text)["values"] if v["op"] == "param"}
    checkpoint = tmp_path / "shared.safetensors"
    save_safetensors(params, checkpoint)
    graph = source.bind(checkpoint, explicit=True)
    model = source.compile(checkpoint, tmp_path / "shared.tfi", compiler=compiler).bind(checkpoint)
    assert isinstance(model, tfi.TransformerModel) and not model.has_per_layer_inputs()
    assert [model.kv_source(i) for i in range(5)] == [0, 1, 0, 3, 1]
    clean, corrupt = [3, 1, 7, 1, 1, 18], [3, 5, 7, 1, 9, 18]

    def full(tokens, hooks=None):
        args = {"tokens": np.array(tokens), "positions": np.arange(len(tokens))}
        out, _, cache = graph.forward(args, graph.initial_state(), names=None, hooks=hooks)
        return out["logits"], cache

    previous = tfi.device()
    try:
        tfi.set_device("cpu")
        logits, donor = full(clean)
        baseline, _ = full(corrupt)
        expected = np.empty((5, 4))
        for i, h in np.ndindex(expected.shape):
            def replace(x, key):
                x[:, h] = donor[key][:, h]
                return x
            patched, _ = full(corrupt, {f"blocks.{i}.attn.hook_z": replace})
            delta = patched[-1] - baseline[-1]
            expected[i, h] = delta[7] - delta[3]

        tfi.set_device(device)
        np.testing.assert_allclose(model.forward(clean), logits, atol=1e-5)
        np.testing.assert_allclose(model.forward_from(0, model.embed(clean)), logits, atol=1e-5)
        with pytest.raises(ValueError, match="skipped shared K/V producer"):
            model.forward_from(4, donor["blocks.3.hook_resid_post"])
        kv = tfi.KVCache()
        model.forward_cached(clean[:3], kv)
        np.testing.assert_allclose(model.forward_cached(clean[3:], kv), logits[3:], atol=1e-5)
        np.testing.assert_array_equal(kv.keys(2), kv.keys(0))
        np.testing.assert_array_equal(kv.values(4), kv.values(1))
        actual = tfi.patch(model, clean, corrupt, "heads", -1, 7, 3)
        np.testing.assert_allclose(actual["effect"], expected, atol=1e-5)
        # Ablation starts at position zero and still needs the skipped producer.
        def zero(x, key):
            x[:, 2] = 0
            return x

        ablated, _ = full(clean, {"blocks.4.attn.hook_z": zero})
        loss = tfi.next_token_loss(ablated, clean) - tfi.next_token_loss(logits, clean)
        assert tfi.head_ablation(model, clean, mode="zero")[4, 2] == pytest.approx(loss, abs=1e-5)
        args = {"tokens": np.array(clean), "positions": np.arange(len(clean))}
        seed = np.zeros_like(logits)
        seed[-1, [7, 3]] = (1, -1)
        reference = graph.gradients(args, {"logits": seed}, graph.initial_state())
        sites = sorted(set(graph.hook_names()) - graph.initial_state().keys())
        _, gradients = tfi.metric_gradients(model, clean, -1, 7, 3, names=sites)
        for name in sites:
            np.testing.assert_allclose(gradients[name], reference[name], atol=2e-5, err_msg=name)
    finally:
        tfi.set_device(previous)


def test_offline_program_decoder_import(mdl, tfi, compiler, tmp_path):
    checkpoint = tmp_path / "decoder.safetensors"
    ref = DecoderLM(ModelConfig(vocab_size=32, d_model=16, n_heads=4, n_kv_heads=2, d_mlp=24,
                                n_layers=2, max_seq_len=32, qk_norm=True))
    export_model(ref, checkpoint)
    program = mdl.decoder(checkpoint)
    compiled = program.compile(checkpoint, tmp_path / "decoder.tfi", compiler=compiler)
    assert set(json.loads(program.text)) == {"format", "config", "weights", "values", "entries", "state"}
    assert json.loads(program.text) == json.loads(compiled.text)
    before = tfi.TransformerModel.load(str(checkpoint))
    after = compiled.bind(checkpoint)
    assert isinstance(after, tfi.TransformerModel)
    with pytest.raises(ValueError, match="decoder interface"):
        compiled.bind(checkpoint, explicit=True)
    clean, corrupt = [3, 1, 7, 1, 3], [3, 1, 5, 1, 3]
    np.testing.assert_array_equal(before.forward(clean), after.forward(clean))
    np.testing.assert_array_equal(mdl.load(checkpoint).forward(clean), after.forward(clean))

    def effects(model):
        return tfi.patch(model, clean, corrupt, "heads", pos=-1, target=7, other=5, method="exact")["effect"]

    np.testing.assert_array_equal(effects(before), effects(after))


def test_lazy_branch_and_shared_weights(mdl):
    @mdl.model
    def branch():
        flag = mdl.input("enabled", (), "i64")
        row = mdl.input("row", (1,), "i64")
        table = mdl.parameter("w", (2, 3))
        bias = mdl.input("bias", (1, 3))
        assert table is mdl.parameter("w", (2, 3))
        return mdl.cond(flag, lambda ids, w, b: mdl.embedding(ids, w) + b,
                        lambda ids, w, b: b * 2, row, table, bias)

    model = branch().bind(weights={"w": np.ones((2, 3), dtype=np.float32)})
    inputs = {"enabled": np.int64(0), "row": np.array([99], dtype=np.int64), "bias": np.ones((1, 3), dtype=np.float32)}
    # An out-of-range token in the unchosen branch must never be read.
    out = model.forward(inputs)[0]["output"]
    np.testing.assert_array_equal(out, 2)
    grad = model.gradients(inputs, {"output": np.ones_like(out)})
    np.testing.assert_array_equal(grad["w"], 0)
    np.testing.assert_array_equal(grad["bias"], 2)
    with pytest.raises(IndexError, match="token"):
        model.forward(dict(inputs, enabled=np.int64(1)))


def test_broadcast_adjoint(mdl):
    @mdl.model
    def build():
        x = mdl.input("x", ("batch", 2, 3))
        w = mdl.input("weight", (3, 4))
        b = mdl.input("bias", (4,))
        g = mdl.input("gain", (4,))
        h = mdl.normalize(x @ w, g, b, norm="layernorm")
        h = mdl.slice(h, -1, 0, 3)
        y = mdl.softcap((h - mdl.mean(h, 1, keepdims=True)) / (mdl.activate(h, "sigmoid") + 1), 1.5)
        return {"y": mdl.sum(y, axis=0), "z": mdl.sum(y, axis=1)}

    torch.manual_seed(73)
    params = {k: torch.randn(shape, requires_grad=True)
              for k, shape in dict(x=(3, 2, 3), weight=(3, 4), bias=(4,), gain=(4,)).items()}
    h = F.layer_norm(params["x"] @ params["weight"], (4,), params["gain"], params["bias"])[..., :3]
    ref = 1.5 * torch.tanh(((h - h.mean(1, keepdim=True)) / (h.sigmoid() + 1)) / 1.5)
    ref = {"y": ref.sum(0), "z": ref.sum(1)}
    seeds = {key: torch.randn_like(y) for key, y in ref.items()}
    torch.autograd.backward(list(ref.values()), list(seeds.values()))
    inputs = {key: as_numpy(value) for key, value in params.items()}
    model = build().bind()
    actual = model.forward(inputs)[0]
    for key, value in ref.items():
        close(actual[key], as_numpy(value))
    grads = model.gradients(inputs, {key: as_numpy(value) for key, value in seeds.items()})
    for key, value in params.items():
        close(grads[key], as_numpy(value.grad))


def test_offline_program_preserves_broadcast_and_fanout(mdl, compiler, tmp_path):
    @mdl.model
    def model():
        x = mdl.input("x", ("rows", 4))
        bias = mdl.input("b", (4,))
        y = mdl.activate(x, "relu") * bias
        z = mdl.activate(x, "tanh")
        return {"y": y, "z": z, "product": z * x}

    path = tmp_path / "empty.safetensors"
    save_safetensors({}, path)
    compiled = model().compile(path, tmp_path / "broadcast.tfi", compiler=compiler)
    assert "glu" not in json.loads(compiled.text)["schedule"]["kernels"]
    x = np.arange(-4, 4, dtype=np.float32).reshape(2, 4)
    b = np.arange(4, dtype=np.float32)
    result = compiled.bind(path).forward({"x": x, "b": b})[0]
    close(result["y"], np.maximum(x, 0) * b)
    close(result["product"], np.tanh(x) * x)
