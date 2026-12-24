"""MDL programs checked against independent PyTorch computations and the fast decoder."""
import json
import subprocess

import numpy as np
import pytest
import torch

from indranet import DecoderLM, ModelConfig
from indranet.export import export_model, save_safetensors


def as_numpy(x):
    return x.detach().cpu().numpy()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("options", [
    dict(norm_position="post", norm="layernorm", positional="learned", mlp="mlp", bias=True),
    dict(norm_position="post", norm="none", positional="sinusoidal", mlp="none"),
    dict(norm_position="sandwich", norm="none"),
    dict(norm_position="sandwich", positional="alibi", attn_logit_softcap=2.0),
    dict(mlp="none", parallel_residual=True),
    dict(n_kv_heads=2, qk_norm=True, rope_scaling=dict(type="linear", factor=2.0),
         layer_overrides={1: dict(d_mlp=40, sliding_window=3)}),
])
def test_export_keeps_native_blocks(tfi, tmp_path, options):
    cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=2, max_seq_len=32, **options)
    path = tmp_path / "model.safetensors"
    export_model(DecoderLM(cfg), path)
    program = json.loads(tfi.read_metadata(str(path))["tfi_program"])
    resolved = json.loads(program["config"])
    assert resolved["norm_position"] == cfg.norm_position
    assert resolved["parallel_residual"] == cfg.parallel_residual
    assert all(v["op"] != "tensor" for v in program["values"])
    assert sum(s["op"] == "attention_vjp" for s in program["reverse"]["steps"]) == cfg.n_layers
    for layer in range(cfg.n_layers):
        ports = {v["port"]: v for v in program["values"] if v["layer"] == layer}
        group = ports["q_proj"]["group"]
        assert group >= 0 and group == ports["k_proj"]["group"] == ports["v_proj"]["group"]
        if cfg.mlp == "swiglu":
            assert ports["hidden"]["kernel"] == "glu"


def test_compiled_decoder_regions(tfi, compiler, tmp_path, capfd):
    from examples.mdl_decoder import decoder
    torch.manual_seed(50)
    ref = DecoderLM(ModelConfig(vocab_size=32, d_model=16, n_heads=4, d_mlp=24, n_layers=2,
                                tie_embeddings=True, max_seq_len=32))
    checkpoint, path = tmp_path / "decoder.safetensors", tmp_path / "decoder.tfi"
    export_model(ref, checkpoint)
    source = decoder(32, 16, 4, 24, 2)
    compiled = source.compile(checkpoint, path, compiler=compiler, dump_mlir=True)
    dump = capfd.readouterr().err
    for op in ("seed", "vjp", "accumulate", "project_group", "view", "glu"):
        assert "tfi." + op in dump
    assert "hook_" not in dump
    data = json.loads(compiled)
    assert set(data) == {"format", "config", "weights", "bindings", "layout", "values", "entries", "state", "reverse"}
    assert data["format"] == "tfi.program" and data["reverse"]["steps"]
    direct = tfi.TransformerModel.load(str(checkpoint))
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path))
    assert not model.has_per_layer_inputs() and model.kv_source(1) == 1
    tokens, corrupt = [1, 7, 7, 2, 1], [1, 5, 7, 2, 1]
    expected, cache = direct.run_with_cache(tokens)
    actual, acts = model.run_with_cache(tokens)
    np.testing.assert_array_equal(actual, expected)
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

    # Both directions and their dependencies must be checked before binding.
    for field in ("reverse", "layout", "values", "bindings"):
        broken = json.loads(compiled)
        del broken[field]
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            tfi.TransformerModel.load_program(str(checkpoint), str(path))
    for field in ("targets", "reads", "id", "op", "last_use", "source", "name"):
        broken = json.loads(compiled)
        if field == "source":
            broken["layout"]["layers"][1]["source"] = 0
        elif field == "name":
            broken["bindings"] = {"embed.weight": "ln_final.weight"}
        elif field == "last_use":
            broken["reverse"]["last_use"][0] += 1
        else:
            step = next(x for x in broken["reverse"]["steps"] if x["op"] == "attention_vjp")
            step[field] = {"targets": [], "reads": [], "id": -1, "op": "add_vjp"}[field]
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            tfi.TransformerModel.load_program(str(checkpoint), str(path))


def test_reject_unrepresentable_mdl(tfi, compiler, tmp_path):
    from examples.mdl_decoder import decoder
    source = decoder(32, 16, 4, 24, 2)
    path = tmp_path / "decoder.tfi"
    original = source.compile(output=path, compiler=compiler, max_seq_len=256)
    assert json.loads(json.loads(original)["config"])["max_seq_len"] == 256
    for change in ("output", "state", "shape", "forward_ref", "op"):
        data = json.loads(source.text)
        node = next(v for v in data["values"] if v["op"] == "normalize")
        if change == "output":
            data["outputs"]["extra"] = 0
        elif change == "state":
            data["state"].popitem()
        elif change == "shape":
            node["shape"][-1] += 1
        elif change == "forward_ref":
            node["inputs"][0] = len(data["values"])
        else:
            node["op"] = "unsupported"
        with pytest.raises(subprocess.CalledProcessError) as error:
            tfi.mdl.Definition(json.dumps(data)).compile(output=path, compiler=compiler)
        assert error.value.returncode == 1 and path.read_text() == original


def test_conflicting_residual_declaration(compiler):
    from indranet_compiler import decoder, mdl
    cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=1, parallel_residual=True)
    graph = json.loads(decoder(cfg.to_dict()).text)
    entry = next(v for v in graph["values"] if v["op"] == "residual")
    entry["attrs"]["parallel"] = False
    with pytest.raises(subprocess.CalledProcessError):
        mdl.Definition(json.dumps(graph)).compile(compiler=compiler, max_seq_len=32)


def test_implicit_mlp_width(tfi, compiler, tmp_path):
    from examples.mdl_decoder import decoder
    checkpoint, path = tmp_path / "implicit.safetensors", tmp_path / "implicit.tfi"
    cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=2)
    export_model(DecoderLM(cfg), checkpoint)
    # The training config leaves d_mlp unset. Both definitions resolve the same width.
    decoder(32, 16, 4, 64, 2).compile(checkpoint, path, compiler=compiler)
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path))
    tokens = [1, 3, 7]
    np.testing.assert_array_equal(model.forward(tokens), tfi.TransformerModel.load(str(checkpoint)).forward(tokens))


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
    path = tmp_path / "grouped.tfi"
    source.compile(checkpoint, path, compiler=compiler)
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path))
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
    path = tmp_path / "shared.tfi"
    source.compile(checkpoint, path, compiler=compiler)
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path))
    assert isinstance(model, tfi.TransformerModel) and not model.has_per_layer_inputs()
    assert [model.kv_source(i) for i in range(5)] == [0, 1, 0, 3, 1]
    clean, corrupt = [3, 1, 7, 1, 1, 18], [3, 5, 7, 1, 9, 18]

    def full(tokens, hooks=None):
        return model.run_with_cache(tokens, hooks=hooks)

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
        assert set(model.restart_names(4)) == {"blocks.4.hook_resid_pre", "blocks.1.attn.hook_k", "blocks.1.attn.hook_v"}
        for start in (1, 2, 3, 4, 5):
            names = model.restart_names(start)
            replay = model.forward_from(start, donor[names[0]], state={n: donor[n] for n in names[1:]})
            np.testing.assert_allclose(replay, logits, atol=1e-5)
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
        for site in ("blocks.0.attn.hook_k", "blocks.1.attn.hook_v"):
            _, gradients = tfi.metric_gradients(model, clean, -1, 7, 3, names=[site])
            grad = gradients[site]
            direction = grad / np.linalg.norm(grad)

            def metric(delta):
                out = model.forward(clean, hooks={site: lambda x, key: x + delta * direction})
                return out[-1, 7] - out[-1, 3]

            numeric = (metric(.001) - metric(-.001)) / .002
            np.testing.assert_allclose(numeric, np.linalg.norm(grad), atol=3e-4, rtol=2e-3, err_msg=site)
    finally:
        tfi.set_device(previous)


@pytest.mark.parametrize("edit", ["observation", "epsilon"])
def test_mixed_regions(tfi, compiler, tmp_path, capfd, edit):
    """Changing only the first block leaves the second one fully contracted."""
    from examples.mdl_decoder import decoder
    torch.manual_seed(52)
    ref = DecoderLM(ModelConfig(vocab_size=32, d_model=16, n_heads=4, d_mlp=24, n_layers=2,
                                tie_embeddings=True, max_seq_len=32)).eval()
    checkpoint, path = tmp_path / "mixed.safetensors", tmp_path / "mixed.tfi"
    export_model(ref, checkpoint)
    graph = json.loads(decoder(32, 16, 4, 24, 2).text)
    first = next(v for v in graph["values"] if v["op"] == "normalize")
    if edit == "observation":
        first["name"] = "custom_intermediate"
    else:
        first["attrs"]["eps"] = ref.blocks[0].ln1.eps = 0.001
    source = tfi.mdl.Definition(json.dumps(graph))
    program = json.loads(source.compile(checkpoint, path, compiler=compiler, dump_mlir=True))
    dump = capfd.readouterr().err
    assert all(op in dump for op in ("tfi.expr", "tfi.tensor", "tfi.project_group", "tfi.accumulate"))
    assert "custom_intermediate" not in dump
    assert any(v["layer"] == 0 and v["kernel"] == "attention" for v in program["values"])
    assert any(v["layer"] == 1 and v["group"] >= 0 for v in program["values"])
    assert not any(v["layer"] == 1 and v["op"] == "tensor" for v in program["values"])
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path))
    tokens = [1, 7, 3, 2, 1]
    logits, cache = model.run_with_cache(tokens)
    close(logits, as_numpy(ref(torch.tensor([tokens]))[0][0]))
    kv = tfi.KVCache()
    model.forward_cached(tokens[:2], kv)
    close(model.forward_cached(tokens[2:], kv), logits[2:])
    if edit == "observation":
        direct = tfi.TransformerModel.load(str(checkpoint))
        _, expected = direct.run_with_cache(tokens)
        close(cache["custom_intermediate"], expected["blocks.0.hook_attn_in"])
        names = ["custom_intermediate"]
        _, selected = model.run_batch([tokens], names=names, logits="none", rows="all")
        close(selected[0][names[0]], cache[names[0]])
        _, gradients = tfi.metric_gradients(model, tokens, -1, 7, 3)
        _, baseline = tfi.metric_gradients(direct, tokens, -1, 7, 3)
        for name, grad in gradients.items():
            close(grad, baseline["blocks.0.hook_attn_in" if name == names[0] else name])
        corrupt = [1, 2, 3, 2, 1]
        for site in ("resid_pre", "heads"):
            close(tfi.patch(model, tokens, corrupt, site, -1, 7, 3)["effect"],
                  tfi.patch(direct, tokens, corrupt, site, -1, 7, 3)["effect"])


def test_stateless_branches(tfi, compiler, tmp_path):
    """A repeated operand, shared weight, and fan-out all contribute to the derivative."""
    from tfi import mdl

    @mdl.model
    def definition():
        tokens = mdl.input("tokens", ("seq",), "i64")
        table = mdl.parameter("table", (32, 8))
        w = mdl.parameter("matrix", (8, 8))
        gain = mdl.parameter("gain", (8,))
        x = mdl.embedding(tokens, table)
        for i in range(2):
            y = mdl.linear(x, w)
            h = mdl.activate(y, "tanh").named(f"branch{i}")
            diff = h - mdl.reshape(mdl.mean(h, axis=1), ("seq", 1))
            energy = mdl.reshape(mdl.sum(h * h), ("seq", 1))
            x = mdl.block(x + (h * diff + energy / 8) / gain)
        return mdl.linear(x, table)

    torch.manual_seed(53)
    table, matrix = torch.randn(32, 8) / 3, torch.randn(8, 8) / 4
    gain = torch.rand(8) + 1
    checkpoint, path = tmp_path / "weights.safetensors", tmp_path / "branched.tfi"
    save_safetensors(dict(table=table, matrix=matrix, gain=gain), checkpoint)
    program = json.loads(definition().compile(checkpoint, path, compiler=compiler))
    assert program["state"] == [[-1, -1], [-1, -1]]
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path))
    tokens = [1, 4, 6, 3]
    x = table[tokens].requires_grad_()
    watched = {"hook_embed": x}
    for i in range(2):
        h = torch.tanh(x @ matrix.T)
        watched[f"branch{i}"] = h
        x = x + (h * (h - h.mean(-1, keepdim=True)) + (h * h).mean(-1, keepdim=True)) / gain
    expected = x @ table.T
    target = expected[-1, 7] - expected[-1, 3]
    logits, activations = model.run_with_cache(tokens)
    close(logits, as_numpy(expected))
    _, gradients = tfi.metric_gradients(model, tokens, -1, 7, 3, names=list(watched))
    for name, grad in zip(watched, torch.autograd.grad(target, list(watched.values()))):
        close(activations[name], as_numpy(watched[name]))
        close(gradients[name], as_numpy(grad))
    close(model.forward_from(1, activations["blocks.0.hook_resid_post"]), logits)
    kv = tfi.KVCache()
    model.forward_cached(tokens[:2], kv)
    close(model.forward_cached(tokens[2:], kv), logits[2:])
    assert len(kv) == len(tokens)
    assert tfi.generate(model, tokens, max_new_tokens=1) == [int(logits[-1].argmax())]
    for field in ("port", "shape", "inputs", "kernel", "axis", "state", "op", "targets"):
        broken = json.loads(json.dumps(program))
        node = next(v for v in broken["values"] if v["kernel"] == "mean")
        if field == "axis":
            node["tensor"]["axis"] = 0
        elif field == "state":
            broken["state"][0] = [1, 2]
        elif field == "op":
            node["tensor"]["op"] = "unknown"
        elif field == "targets":
            step = next(s for s in broken["reverse"]["steps"] if s["op"] == "multiply_vjp")
            step["targets"].pop()
        else:
            node[field] = {"port": "hook_final", "shape": [-1, 1], "inputs": [9999], "kernel": "sum"}[field]
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            tfi.TransformerModel.load_program(str(checkpoint), str(path))


@pytest.mark.parametrize("fp16", [False, True])
def test_custom_attention(tfi, compiler, tmp_path, fp16):
    """A score transform outside the fused kernel must retain packed causal isolation."""
    from tfi import mdl

    @mdl.model
    def definition():
        tokens = mdl.input("tokens", ("seq",), "i64")
        table = mdl.parameter("table", (32, 8))
        x = mdl.embedding(tokens, table)
        state = {}
        prefix = "blocks.0.attn."

        def project(role):
            out = mdl.linear(x, mdl.parameter(role, (8, 8)))
            y = mdl.transpose(mdl.reshape(out, ("seq", 2, 4)), (1, 0, 2)).named(prefix + "hook_" + role)
            if role == "q":
                return y
            old = mdl.state(prefix + role, (2, "past", 4))
            state[prefix + role] = mdl.concat(old, y, axis=1)
            return state[prefix + role]

        q, k, v = (project(role) for role in "qkv")
        score = mdl.softcap((q @ mdl.transpose(k, (0, 2, 1))) * 0.5, 0.3)
        p = mdl.softmax(mdl.causal_mask(score, window=3)).named(prefix + "hook_pattern")
        z = mdl.transpose(p @ v, (1, 0, 2)).named(prefix + "hook_z")
        y = mdl.block(x + mdl.reshape(z, ("seq", 8)))
        return mdl.linear(y, table), state

    torch.manual_seed(54)
    w = {k: torch.randn(32 if k == "table" else 8, 8) / 3 for k in ("table", "q", "k", "v")}
    checkpoint, path = tmp_path / "weights.safetensors", tmp_path / "attention.tfi"
    save_safetensors(w, checkpoint)
    program = json.loads(definition().compile(checkpoint, path, compiler=compiler))
    assert {"causal_mask", "history_k", "history_v", "softcap"} <= {v["kernel"] for v in program["values"]}
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path), fp16=fp16)
    tokens = [1, 7, 3, 2, 1]
    if fp16:
        w = {key: value.half().float() for key, value in w.items()}
    table = w["table"]
    x = table[tokens].requires_grad_()
    q, k, v = [(x @ w[key].T).reshape(-1, 2, 4).transpose(0, 1) for key in "qkv"]
    pos = torch.arange(len(tokens))
    distance = pos[:, None] - pos[None]
    scores = 0.3 * torch.tanh((q @ k.transpose(-1, -2)) * (0.5 / 0.3))
    p = torch.softmax(scores.masked_fill((distance < 0) | (distance >= 3), -torch.inf), dim=-1)
    logits = (x + (p @ v).transpose(0, 1).reshape(-1, 8)) @ table.T
    expected = as_numpy(logits)
    actual, cache = model.run_with_cache(tokens)
    pattern = "blocks.0.attn.hook_pattern"
    tol = 0.002 if fp16 else 3e-6
    np.testing.assert_allclose(actual, expected, atol=tol)
    np.testing.assert_allclose(cache[pattern], as_numpy(p), atol=tol)
    _, gradients = tfi.metric_gradients(model, tokens, -1, 7, 3, names=["hook_embed", pattern])
    for name, grad in zip(["hook_embed", pattern], torch.autograd.grad(logits[-1, 7] - logits[-1, 3], [x, p])):
        np.testing.assert_allclose(gradients[name], as_numpy(grad), atol=tol)
    kv = tfi.KVCache()
    model.forward_cached(tokens[:2], kv)
    np.testing.assert_allclose(model.forward_cached(tokens[2:], kv), expected[2:], atol=tol)
    np.testing.assert_allclose(kv.keys(0), as_numpy(k), atol=tol)
    prompts = [tokens[:3], tokens, tokens[1:]]
    mask = {pattern: tfi.Intervention.mask([(1, 3, 1, 2)], heads=[1])}
    batch, _ = model.run_batch(prompts, logits="all", hooks=[None, mask, None])
    for i, seq in enumerate(prompts):
        np.testing.assert_allclose(batch[i], model.forward(seq, hooks=mask if i == 1 else None), atol=tol)
    assert tfi.generate_batch(model, prompts, max_new_tokens=3) == [
        tfi.generate(model, seq, max_new_tokens=3) for seq in prompts
    ]


@pytest.mark.parametrize("invalid", ["reduce", "reshape", "unused", "unmasked"])
def test_unsafe_block_rejected(tfi, compiler, invalid):
    """These operations type-check but break packed execution or lose an observation."""
    from tfi import mdl

    @mdl.model
    def definition():
        table = mdl.parameter("table", (32, 8))
        x = mdl.embedding(mdl.input("tokens", ("seq",), "i64"), table)
        if invalid == "reduce":
            y = x + mdl.mean(x, axis=0)
        elif invalid == "reshape":
            y = mdl.reshape(mdl.reshape(x, (2, "seq", 4)), ("seq", 8))
        elif invalid == "unused":
            mdl.activate(x, "tanh").named("invisible")
            y = x + x
        else:
            keys = mdl.transpose(mdl.reshape(x, ("seq", 2, 4)), (1, 0, 2))
            vals = keys * 0.5
            state = {}
            for key, src in zip(("blocks.0.attn.k", "blocks.0.attn.v"), (keys, vals)):
                state[key] = mdl.concat(mdl.state(key, (2, "past", 4)), src, axis=1)
            scores = keys @ mdl.transpose(state["blocks.0.attn.k"], (0, 2, 1))
            z = mdl.softmax(scores) @ state["blocks.0.attn.v"]
            y = mdl.reshape(mdl.transpose(z, (1, 0, 2)), ("seq", 8))
            return mdl.linear(y, table), state
        return mdl.linear(y, table)

    with pytest.raises(subprocess.CalledProcessError):
        definition().compile(compiler=compiler)


def test_kv_edges_with_one_producer(tfi, compiler, tmp_path):
    """Shared source data still gives each persistent update its own edit point."""
    from tfi import mdl

    @mdl.model
    def definition():
        table = mdl.parameter("table", (32, 8))
        x = mdl.embedding(mdl.input("tokens", ("seq",), "i64"), table)
        h = mdl.transpose(mdl.reshape(x, ("seq", 2, 4)), (1, 0, 2))
        state = {k: mdl.concat(mdl.state(k, (2, "past", 4)), h, axis=1)
                 for k in ("blocks.0.attn.k", "blocks.0.attn.v")}
        scores = h @ mdl.transpose(state["blocks.0.attn.k"], (0, 2, 1))
        z = mdl.softmax(mdl.causal_mask(scores)) @ state["blocks.0.attn.v"]
        y = mdl.reshape(mdl.transpose(z, (1, 0, 2)), ("seq", 8))
        return mdl.linear(y, table), state

    checkpoint, path = tmp_path / "shared.safetensors", tmp_path / "shared.tfi"
    table = torch.arange(32 * 8).reshape(32, 8).float() / 256
    save_safetensors({"table": table}, checkpoint)
    definition().compile(checkpoint, path, compiler=compiler)
    model = tfi.TransformerModel.load_program(str(checkpoint), str(path))
    kv = tfi.KVCache()
    tokens = [1, 3, 2]
    logits = model.forward_cached(tokens, kv, hooks={"blocks.0.attn.hook_v": lambda x, name: x * 0})
    close(kv.keys(0), as_numpy(table[tokens].reshape(3, 2, 4).transpose(0, 1)))
    assert not kv.values(0).any() and not logits.any()
    assert model.forward(tokens).any()
