"""Gemma 4 E4B text import, explicit history and reference parity."""
import json
import subprocess

import numpy as np
import pytest

from indranet_hf import Unsupported, convert, tensors, translate_config


def text_config():
    return dict(model_type="gemma4_text", hidden_size=32, intermediate_size=40, head_dim=8, global_head_dim=16,
                num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=6, num_kv_shared_layers=2,
                layer_types=["sliding_attention", "full_attention"] * 3, sliding_window=3, max_position_embeddings=512,
                vocab_size=59, vocab_size_per_layer_input=59, hidden_size_per_layer_input=6, rms_norm_eps=1e-6,
                hidden_activation="gelu_pytorch_tanh", final_logit_softcapping=3.0, tie_word_embeddings=True,
                rope_parameters={"sliding_attention": dict(rope_type="default", rope_theta=10000.0),
                                 "full_attention": dict(rope_type="proportional", rope_theta=1e6,
                                                        partial_rotary_factor=0.25)})


def inputs():
    tokens = np.array([2, 4, 4, 37, 18, 54, 26, 2, 20, 48], dtype=np.int64)
    return {"tokens": tokens, "positions": np.arange(len(tokens))}


def test_gemma4_config():
    c = text_config()
    expected = translate_config(c)
    assert expected["first_shared"] == 4
    assert expected["attention"]["full_attention"] == (16, 1e6, 0.25, 0)
    c.pop("global_head_dim")
    c["per_layer_config"] = {f"{i:02d}": {"head_dim": 16} for i in (1, 3, 5)}
    assert translate_config({"model_type": "gemma4", "text_config": c}) == expected
    with pytest.raises(Unsupported, match="layer index"):
        translate_config(dict(c, per_layer_config={"1": {"head_dim": 8}, **c["per_layer_config"]}))
    for changed in (dict(num_kv_shared_layers=5), dict(attention_k_eq_v=True), dict(enable_moe_block=True),
                    dict(use_double_wide_mlp=True), dict(use_bidirectional_attention="all"), dict(rope_parameters={}),
                    dict(per_layer_config={"1": {"num_key_value_heads": 1}}), dict(tie_word_embeddings=False)):
        with pytest.raises(Unsupported):
            translate_config(dict(c, **changed))


def test_proportional_rope(tfi):
    from indranet_hf.gemma4 import _rotate
    mdl = tfi.mdl

    @mdl.model
    def rotate():
        return _rotate(mdl.input("x", (2, "rows", 16)), mdl.input("pos", ("rows",), "i64"), 1e6, 0.25)

    x = np.random.default_rng(42).normal(size=(2, 4, 16)).astype(np.float32)
    pos = np.array([0, 1, 8, 97], dtype=np.int64)
    frequencies = (1e6 ** (-np.arange(2) / 8)).astype(np.float32)
    angles = pos[:, None].astype(np.float32) * frequencies
    expected = x.copy()
    a, b = x[..., :2], x[..., 8:10]
    expected[..., :2] = a * np.cos(angles) - b * np.sin(angles)
    expected[..., 8:10] = b * np.cos(angles) + a * np.sin(angles)
    output, _, _ = rotate().bind().forward({"x": x, "pos": pos})
    np.testing.assert_allclose(output["output"], expected, atol=1e-6)


@pytest.fixture
def checkpoint(tmp_path, tfi, request):
    from indranet_hf.gemma4 import decoder
    config = dict(model_type="gemma4", text_config=text_config())
    if hasattr(request, "param"):
        config["text_config"]["num_kv_shared_layers"] = request.param
    (tmp_path / "config.json").write_text(json.dumps(config))
    graph = json.loads(decoder(translate_config(config)).text)
    rng = np.random.default_rng(2)
    weights = {}
    for v in graph["values"]:
        if v["op"] != "param":
            continue
        shape = tuple(v["shape"])
        x = rng.normal(0, .05, shape) if len(shape) == 2 else np.ones(shape)
        if v["name"] == "layers.1.layer_scalar":
            x.fill(0.75)
        weights["model.language_model." + v["name"]] = ("F32", shape, lambda x=x: x)
    ignored = ["audio_tower.a", "vision_tower.v", "embed_vision.w", "embed_audio.w"]
    if config["text_config"]["num_kv_shared_layers"]:
        ignored.append("language_model.layers.4.self_attn.k_proj.weight")
    for key in ignored:
        weights["model." + key] = ("F32", (1,), lambda: np.zeros(1))
    tensors.write(tmp_path / "model.safetensors", weights, {})
    path = tmp_path / "text.safetensors"
    summary = convert(tmp_path, path, dtype="float16")
    assert summary["tensors"] == len(weights) - len(ignored)
    return path


def test_text_only(checkpoint, tfi):
    model = tfi.mdl.BoundProgram.load(str(checkpoint), fp16=True)
    empty, args = model.initial_state(), inputs()
    assert len(empty) == 8 and empty["blocks.3.attn.k"].shape == (2, 0, 16)
    assert "blocks.4.attn.k" not in empty
    out, state, cache = model.forward(args, empty, names=None)
    assert np.abs(out["logits"]).max() <= 3
    assert cache["blocks.4.hook_per_layer_input"].shape == (10, 6)
    assert np.all(cache["blocks.4.attn.hook_pattern"][:, -1, :-3] == 0)
    assert np.all(cache["blocks.5.attn.hook_pattern"][:, -1, :-3] > 0)
    _, past, _ = model.forward({k: v[:5] for k, v in args.items()}, empty)
    suffix, end, _ = model.forward({k: v[5:] for k, v in args.items()}, past)
    np.testing.assert_allclose(suffix["logits"], out["logits"][5:], atol=1e-5)
    for k in state:
        np.testing.assert_allclose(end[k], state[k], atol=1e-5)
        np.testing.assert_allclose(past[k], state[k][:, :5], atol=1e-5)
    edited, _, hooks = model.forward(args, empty, hooks={"blocks.2.attn.hook_v": lambda v, name: v * 0},
                                     names=["blocks.4.attn.hook_z"])
    np.testing.assert_array_equal(hooks["blocks.4.attn.hook_z"], 0)
    assert not np.allclose(edited["logits"], out["logits"])


@pytest.fixture(params=["cpu", "gpu"])
def compiled_decoder(checkpoint, tfi, compiler, tmp_path, metal_device_available, request):
    if request.param == "gpu" and not metal_device_available:
        pytest.skip("needs a Metal device")
    file = tmp_path / "decoder.tfi"
    subprocess.run([compiler, checkpoint, "-o", file], check=True)
    compiled = tfi.mdl.Program(file.read_text())
    assert len(json.loads(compiled.text)["transformer"]["layers"]) == 6
    native = compiled.bind(checkpoint)
    assert isinstance(native, tfi.TransformerModel)
    previous = tfi.device()
    try:
        tfi.set_device(request.param)
        yield native, tfi.mdl.BoundProgram.load(str(checkpoint), str(file))
    finally:
        tfi.set_device(previous)


def test_embedded_compile(checkpoint, compiled_decoder, tfi):
    model, graph = compiled_decoder
    assert model.has_per_layer_inputs()
    assert [model.kv_source(i) for i in range(6)] == [0, 1, 2, 3, 2, 3]
    assert "blocks.4.attn.hook_v" not in model.hook_names()
    original = tfi.mdl.decoder(checkpoint).bind(checkpoint, explicit=True)
    args = inputs()
    tokens = args["tokens"].tolist()
    empty = graph.initial_state()
    expected, state, cache = original.forward(args, empty, names=None)
    np.testing.assert_allclose(graph.forward(args, empty)[0]["logits"], expected["logits"], atol=1e-5)
    sites = sorted(cache.keys() - empty.keys())
    actual, acts = model.run_with_cache(tokens, names=sites)
    np.testing.assert_allclose(actual, expected["logits"], atol=1e-5)
    for name in sites:
        np.testing.assert_allclose(acts[name], cache[name], atol=3e-5, err_msg=name)
    kv = tfi.KVCache()
    for start, stop in ((0, 2), (2, 6), (6, 9), (9, 10)):
        out = model.forward_cached(tokens[start:stop], kv)
        np.testing.assert_allclose(out, expected["logits"][start:stop], atol=1e-5)
        assert len(kv) == stop
        for i in range(4):
            for k, read in (("k", kv.keys), ("v", kv.values)):
                np.testing.assert_allclose(read(i), state[f"blocks.{i}.attn.{k}"][:, :stop], atol=2e-5)
    np.testing.assert_array_equal(kv.keys(4), kv.keys(2))
    np.testing.assert_array_equal(kv.values(5), kv.values(3))
    for embedded in (tfi.TransformerModel.load(str(checkpoint)), tfi.mdl.load(checkpoint)):
        assert isinstance(embedded, tfi.TransformerModel)
        np.testing.assert_array_equal(embedded.forward(tokens), model.forward(tokens))
    # The edit must reach every reader, even across the window boundary.
    for name in ("blocks.2.attn.hook_v", "blocks.1.hook_per_layer_input", "blocks.3.hook_per_layer_out"):
        edits = {name: lambda x, name: x * 0}
        out, _, post = graph.forward(args, empty, hooks=edits, names=["blocks.4.attn.hook_z"])
        edited, captured = model.run_with_cache(tokens, hooks=edits, names=list(post))
        np.testing.assert_allclose(edited, out["logits"], atol=1e-5)
        for key in post:
            np.testing.assert_allclose(captured[key], post[key], atol=3e-5)


def test_decoder_gradients(compiled_decoder, tfi):
    model, program = compiled_decoder
    args = inputs()
    tokens, state = args["tokens"].tolist(), program.initial_state()
    logits = program.forward(args, state)[0]["logits"]
    seed = np.zeros_like(logits)
    seed[-1, [7, 3]] = (1, -1)
    reference = program.gradients(args, {"logits": seed}, state)
    sites = sorted(set(program.hook_names()) - state.keys())
    metric, grads = tfi.metric_gradients(model, tokens, -1, 7, 3, names=sites)
    assert metric == pytest.approx(logits[-1, 7] - logits[-1, 3], abs=1e-5)
    assert set(grads) == set(sites)
    for name in sites:
        np.testing.assert_allclose(grads[name], reference[name], atol=3e-5, rtol=2e-4, err_msg=name)

    # The integrated run edits hook_embed before the per-layer projection.
    # The other embedding table must keep the corrupted token IDs.
    clean = dict(args, tokens=args["tokens"].copy())
    clean["tokens"][[1, 4]] = (9, 7)
    names = [f"blocks.{i}.attn.hook_z" for i in range(6)]
    captures = names + ["hook_embed"]
    donor, base = [program.forward(a, state, names=captures)[2] for a in (clean, args)]
    middle = (donor["hook_embed"] + base["hook_embed"]) * .5
    mid = program.gradients(args, {"logits": seed}, state, hooks={"hook_embed": lambda a, key: middle})
    expected = [((donor[k] - base[k]) * (reference[k] + mid[k]) * .5).sum((0, 2)) for k in names]
    actual = tfi.patch(model, clean["tokens"].tolist(), tokens, "heads", -1, 7, 3, method="attribution", steps=2)
    np.testing.assert_allclose(actual["effect"], expected, atol=5e-5, rtol=2e-4)


def test_decoder_jacobian(checkpoint, compiled_decoder, tfi):
    model, _ = compiled_decoder
    # Seed the final residual directly. The lens averages over positions
    # after skipping the first two and excluding the final token.
    source = json.loads(tfi.mdl.decoder(checkpoint).text)
    last = next(i for i, v in enumerate(source["values"]) if v["name"] == "blocks.5.hook_resid_post")
    source["outputs"] = {"residual": last}
    program = tfi.mdl.Program(json.dumps(source)).bind(checkpoint, explicit=True)
    args = inputs()
    lens = tfi.fit_jacobian_lens(model, [args["tokens"].tolist()], layers=[0, 4], skip_first=2)
    # Stopping above the K/V producer still requires its forward activations.
    short = tfi.fit_jacobian_lens(model, [args["tokens"].tolist()], layers=[4], skip_first=2)
    np.testing.assert_allclose(short.jacobian(4), lens.jacobian(4), atol=1e-6)
    for j in (1, 9):
        seed = np.zeros((len(args["tokens"]), model.d_model), np.float32)
        seed[2:-1, j] = 1
        grads = program.gradients(args, {"residual": seed}, program.initial_state())
        for i in (0, 4):
            expected = grads[f"blocks.{i}.hook_resid_post"][2:-1].mean(0)
            np.testing.assert_allclose(lens.jacobian(i)[j], expected, atol=5e-5, rtol=2e-4)


def test_decoder_batch(compiled_decoder, tfi):
    model, graph = compiled_decoder
    args = inputs()
    tokens = args["tokens"].tolist()
    lengths = [5, 1, 5]
    prefix = model.prefill([tokens[:5], tokens[:1]])
    suffixes = [tokens[5:], tokens[1:], tokens[5:8]]
    site = "blocks.4.attn.hook_pattern"
    # Sharing a prefix in a batch and reusing it later must both be read-only.
    for _ in range(2):
        logits, caches = model.run_batch(suffixes, prefix=prefix, prefix_of=[0, 1, 0], logits="all", names=[site])
        for i, n in enumerate(lengths):
            data = {k: v[:n + len(suffixes[i])] for k, v in args.items()}
            out, _, acts = graph.forward(data, graph.initial_state(), names=[site])
            np.testing.assert_allclose(logits[i], out["logits"][n:], atol=1e-5)
            np.testing.assert_allclose(caches[i][site], acts[site][:, n:], atol=1e-5)
    hooks = {"blocks.4.hook_per_layer_out": lambda x, name: 0.25 * x}
    regular = tfi.generate(model, tokens, max_new_tokens=8, hooks=hooks)
    assert tfi.generate(model, tokens, max_new_tokens=8, hooks=hooks, speculate=3, draft=model) == regular
    prompts = [tokens, tokens[:4]]
    generated = tfi.generate_batch(model, prompts, max_new_tokens=4)
    for prompt, answer in zip(prompts, generated):
        assert answer == tfi.generate(model, prompt, max_new_tokens=4)
        for i, token in enumerate(answer):
            ids = np.array(prompt + answer[:i], dtype=np.int64)
            out, _, _ = graph.forward({"tokens": ids, "positions": np.arange(len(ids))}, graph.initial_state())
            assert token == out["logits"][-1].argmax()


def test_decoder_analysis(compiled_decoder, tfi):
    model, graph = compiled_decoder
    clean = [2, 4, 4, 37, 18, 26]
    corrupt = [2, 1, 4, 37, 9, 26]
    pos = 4

    def full(ids, hooks=None, names=()):
        args = {"tokens": np.array(ids, dtype=np.int64), "positions": np.arange(len(ids))}
        out, _, cache = graph.forward(args, graph.initial_state(), hooks=hooks, names=names)
        return out["logits"], cache

    def metric(logits):
        return logits[pos, 7] - logits[pos, 3]

    logits, donor = full(clean, names=None)
    base = metric(full(corrupt)[0])
    for site in ("resid_pre", "resid_post", "mlp_out", "heads"):
        effect = tfi.patch(model, clean, corrupt, site, pos=pos, target=7, other=3)["effect"]
        expected = np.empty((6, 4 if site == "heads" else len(clean)))
        for i, j in np.ndindex(expected.shape):
            name = f"blocks.{i}." + ("attn.hook_z" if site == "heads" else "hook_" + site)

            def edit(x, key):
                if site == "heads":
                    x[:, j] = donor[key][:, j]
                else:
                    x[j] = donor[key][j]
                return x

            expected[i, j] = metric(full(corrupt, {name: edit})[0]) - base
        np.testing.assert_allclose(effect, expected, atol=2e-5, err_msg=site)
        if site != "heads":
            np.testing.assert_array_equal(effect[4:, :pos], 0)
    dla = tfi.direct_logit_attribution(model, clean, pos, 7, 3)
    assert "L1.ple" in dla["labels"]
    assert dla["sum"] == pytest.approx(dla["actual"], abs=1e-5)
    uncapped = 3 * np.arctanh(logits[pos] / 3)
    assert dla["sum"] == pytest.approx(uncapped[7] - uncapped[3], abs=1e-5)

    def zero(x, key):
        x[:, 2] = 0
        return x

    ablated = full(clean, {"blocks.4.attn.hook_z": zero})[0]
    loss = tfi.next_token_loss(ablated, clean) - tfi.next_token_loss(logits, clean)
    assert tfi.head_ablation(model, clean, mode="zero")[4, 2] == pytest.approx(loss, abs=1e-5)
    with pytest.raises(ValueError, match="producer"):
        tfi.patch_edges(model, clean, corrupt, [(1, 0, 4, 2, "v")], pos, 7, 3)
    # Isolate the direct path through Q, freezing the per-layer branch too.
    _, baseline = full(corrupt, names=None)
    writer, reader = "blocks.3.attn.hook_z", "blocks.4.attn.hook_z"

    def swap(values, index):
        def replace(x, key):
            x[:, index] = values[key][:, index]
            return x
        return replace

    edits = {writer: swap(donor, 0)}
    for name in ("blocks.3.hook_mlp_out", "blocks.3.hook_per_layer_out"):
        edits[name] = lambda x, key: baseline[key]
    _, isolated = full(corrupt, edits, names=["blocks.4.attn.hook_q"])
    _, induced = full(corrupt, {"blocks.4.attn.hook_q": lambda x, key: isolated[key]}, names=[reader])
    expected = metric(full(corrupt, {reader: swap(induced, 2)})[0]) - base
    edges = tfi.patch_edges(model, clean, corrupt, [(3, 0, 4, 2, "q")], pos, 7, 3)
    assert edges["effect"].item() == pytest.approx(expected, abs=1e-5)

    producer = tfi.head_weights(model, 2, 1)
    reader = tfi.head_weights(model, 4, 1)
    for key in ("W_K", "W_V"):
        np.testing.assert_array_equal(producer[key], reader[key])
    comp = tfi.composition_scores(model)
    assert np.isfinite(comp["q"][12, 16])
    for key in ("k", "v"):
        assert np.isfinite(comp[key][4, 16]) and np.isnan(comp[key][12, 16])


@pytest.mark.parametrize("checkpoint", [0, 2], indirect=True)
def test_resident_patch(checkpoint, tfi, compiler, tmp_path, metal_device_available):
    if not metal_device_available:
        pytest.skip("needs a Metal device")
    program = tfi.mdl.decoder(checkpoint).compile(checkpoint, tmp_path / "decoder.tfi", compiler=compiler)
    clean = inputs()["tokens"].tolist()
    corrupt = [2, 9, 4, 37, 9, 54, 27, 2, 20, 48]

    def effects(model):
        return tfi.patch(model, clean, corrupt, "resid_pre", -1, 7, 3)["effect"]

    previous, threads = tfi.device(), tfi.num_threads()
    key = "patching.batch_rows"
    try:
        tfi.set_device("cpu")
        model = program.bind(checkpoint)
        expected = effects(model)
        tfi.set_device("gpu")
        tfi.set_num_threads(2)
        # All layers join one pass. Later segments must preserve the live rows
        # of earlier producers, even when only the predictor survives the MLP.
        tfi.set_settings({key: 512})
        np.testing.assert_allclose(effects(model), expected, atol=2e-5)
        half = program.bind(checkpoint, fp16=True)
        np.testing.assert_allclose(effects(half), expected, atol=0.01)
        # Two baselines and a joined pass use fewer runs than per-projection offload.
        runs, retries = half.half_counts
        assert 0 < runs < 12 and retries == 0
        # A gradient pass with half-stored weights must still record FP32
        # products. The converted fixture already stores the matrices as FP16.
        sites = ["hook_embed", "blocks.2.attn.hook_k", "blocks.4.hook_per_layer_input"]
        metric, grads = tfi.metric_gradients(half, clean, -1, 7, 3, names=sites)
        assert half.half_counts == (runs, retries)
        ref_metric, reference = tfi.metric_gradients(model, clean, -1, 7, 3, names=sites)
        assert metric == pytest.approx(ref_metric, abs=1e-5)
        for name in sites:
            np.testing.assert_allclose(grads[name], reference[name], atol=3e-5, err_msg=name)
        mixed = tfi.patch(half, clean, corrupt, "resid_pre", -1, 7, 3, method="mixed", verify=60)
        np.testing.assert_allclose(mixed["effect"], effects(half), atol=1e-5)
        # Multiple waves share a read-only prefix. Some batches start after
        # both K/V producers, with no live producer rows of their own.
        tfi.set_settings({key: 8})
        np.testing.assert_allclose(effects(model), expected, atol=2e-5)
    finally:
        tfi.reset_setting(key)
        tfi.set_num_threads(threads)
        tfi.set_device(previous)


def test_gemma4_refuses_unknown_weights(checkpoint, tmp_path):
    source = tmp_path / "model.safetensors"
    shards = tensors.Shards([source])
    weights = {k: (shards.dtype(k), shards.shape(k), lambda k=k: shards.get(k)) for k in shards.names()}
    weights["model.language_model.extra"] = ("F32", (1,), lambda: np.zeros(1))
    tensors.write(source, weights, {})
    with pytest.raises(Unsupported, match="no IndraNet counterpart"):
        convert(tmp_path, checkpoint)
    del weights["model.language_model.extra"]
    weights["model.language_model.embed_tokens_per_layer.weight"] = ("F32", (1, 2), lambda: np.zeros((1, 2)))
    tensors.write(source, weights, {})
    with pytest.raises(Unsupported, match="has shape"):
        convert(tmp_path, checkpoint)


def test_gemma4_transformers(tfi, tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4ForCausalLM"):
        pytest.skip("needs Transformers with Gemma 4")
    import torch
    torch.manual_seed(7)
    config = transformers.Gemma4TextConfig(**text_config())
    config._attn_implementation = "eager"
    ref = transformers.Gemma4ForCausalLM(config).eval()
    ref.model.layers[1].layer_scalar.fill_(0.75)
    ref.save_pretrained(tmp_path)
    path = tmp_path / "text.safetensors"
    convert(tmp_path, path)
    program = tfi.mdl.decoder(path)
    model = program.bind(path, explicit=True)
    args, state = inputs(), model.initial_state()
    residuals = []
    for layer in ref.model.layers:
        layer.register_forward_hook(lambda mod, args, out: residuals.append(out))
    expected = ref(torch.tensor(args["tokens"][None]), use_cache=False, output_attentions=True)
    out, _, cache = model.forward(args, state, names=None)

    def close(actual, target):
        np.testing.assert_allclose(actual, target, atol=1e-4 * max(np.abs(target).max(), 1e-6))

    close(out["logits"], expected.logits[0].detach().numpy())
    for i, residual in enumerate(residuals):
        close(cache[f"blocks.{i}.hook_resid_post"], residual[0].detach().numpy())
        close(cache[f"blocks.{i}.attn.hook_pattern"], expected.attentions[i][0].detach().numpy())
    sites = [f"blocks.{i}.hook_resid_post" for i in range(len(residuals))]
    metric = expected.logits[0, -1, 7] - expected.logits[0, -1, 3]
    reference = torch.autograd.grad(metric, residuals, retain_graph=True)
    _, native = tfi.metric_gradients(program.bind(path), args["tokens"].tolist(), -1, 7, 3, names=sites)
    for site, gradient in zip(sites, reference):
        close(native[site], gradient[0].numpy())
    seed = torch.randn_like(expected.logits)
    expected.logits.backward(seed)
    grads = model.gradients(args, {"logits": seed[0].numpy()}, state)
    for key, param in ref.model.named_parameters():
        if param.grad is not None:
            close(grads[key], param.grad.numpy())
