"""Gemma 4 E4B text import, compiled state and reference parity."""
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


TOKENS = [2, 4, 4, 37, 18, 54, 26, 2, 20, 48]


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


def test_proportional_rope(tfi, checkpoint):
    model = tfi.TransformerModel.load(str(checkpoint))
    _, cache = model.run_with_cache(TOKENS, names=["blocks.1.hook_attn_in", "blocks.1.attn.hook_q"])
    shards = tensors.Shards([checkpoint])
    key = "layers.1.self_attn.q_proj.weight"
    weight = tensors.to_f32(shards.get(key), shards.dtype(key))
    q = cache["blocks.1.hook_attn_in"] @ weight.T
    q = q.reshape(len(TOKENS), 4, 16).transpose(1, 0, 2)
    x = q / np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + 1e-6)
    angles = np.arange(len(TOKENS))[:, None] * 1e6 ** (-np.arange(2) / 8)
    expected = x.copy()
    a, b = x[..., :2], x[..., 8:10]
    expected[..., :2] = a * np.cos(angles) - b * np.sin(angles)
    expected[..., 8:10] = b * np.cos(angles) + a * np.sin(angles)
    np.testing.assert_allclose(cache["blocks.1.attn.hook_q"], expected, atol=2e-5)


@pytest.fixture
def converter(compiler, monkeypatch):
    monkeypatch.setenv("TFI_COMPILER", str(compiler))


@pytest.fixture
def checkpoint(tmp_path, tfi, converter, request):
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
    model = tfi.TransformerModel.load(str(checkpoint), fp16=True)
    out, cache = model.run_with_cache(TOKENS)
    assert np.abs(out).max() <= 3
    assert cache["blocks.4.hook_per_layer_input"].shape == (10, 6)
    assert np.all(cache["blocks.4.attn.hook_pattern"][:, -1, :-3] == 0)
    assert np.all(cache["blocks.5.attn.hook_pattern"][:, -1, :-3] > 0)
    kv = tfi.KVCache()
    model.forward_cached(TOKENS[:5], kv)
    suffix = model.forward_cached(TOKENS[5:], kv)
    # Cached FP16 execution rounds K/V, including the current rows.
    full = tfi.KVCache()
    reference = model.forward_cached(TOKENS, full)
    # A one-step FP16 change in an earlier layer can move a small downstream
    # key by multiple steps (3.05e-5 at layer 3 on x86-64-v3).
    np.testing.assert_allclose(suffix, reference[5:], rtol=np.finfo(np.float16).eps, atol=1e-4)
    np.testing.assert_array_equal(suffix.argmax(axis=1), reference[5:].argmax(axis=1))
    for i in range(6):
        for kind, part, whole in (("keys", kv.keys, full.keys), ("values", kv.values, full.values)):
            np.testing.assert_allclose(part(i), whole(i), rtol=np.finfo(np.float16).eps, atol=3.1e-5,
                                       err_msg=f"layer {i} {kind}")
    edited, hooks = model.run_with_cache(TOKENS, hooks={"blocks.2.attn.hook_v": lambda v, name: v * 0},
                                         names=["blocks.4.attn.hook_z"])
    np.testing.assert_array_equal(hooks["blocks.4.attn.hook_z"], 0)
    assert not np.allclose(edited, out)


@pytest.mark.parametrize("chunks", [(TOKENS,), (TOKENS[:5], TOKENS[5:])], ids=["whole", "split"])
def test_fp16_kv_storage(checkpoint, tfi, chunks):
    model = tfi.TransformerModel.load(str(checkpoint), fp16=True)
    kv = tfi.KVCache()
    expected = {}

    # Round each run's own activations independently of the cache implementation.
    def record(x, name):
        expected.setdefault(name, []).append(x.astype(np.float16))

    captures = {n: record for n in model.hook_names() if n.endswith((".attn.hook_k", ".attn.hook_v"))}
    for chunk in chunks:
        model.forward_cached(chunk, kv, captures=captures)
    for i in range(6):
        for kind, read in (("k", kv.keys), ("v", kv.values)):
            name = f"blocks.{model.kv_source(i)}.attn.hook_{kind}"
            want = np.concatenate(expected[name], axis=1)
            np.testing.assert_array_equal(read(i), want, err_msg=f"layer {i} {name}")


@pytest.fixture(params=["cpu", "gpu"])
def compiled_decoder(checkpoint, tfi, compiler, tmp_path, metal_device_available, request):
    if request.param == "gpu" and not metal_device_available:
        pytest.skip("needs a Metal device")
    file = tmp_path / "decoder.tfi"
    subprocess.run([compiler, checkpoint, "-o", file], check=True)
    program = json.loads(file.read_text())
    assert len(program["layout"]["layers"]) == 6
    values = program["values"]
    reverse = program["reverse"]["steps"]
    assert sum(s["op"] == "side_vjp" for s in reverse) == 6
    assert sum(s["op"] == "key_vjp" for s in reverse) == 4
    step = next(s for s in reverse if s["op"] == "attention_vjp" and values[s["id"]]["layer"] == 4)
    assert step["targets"][1:] == program["state"][2] == program["state"][4]
    native = tfi.TransformerModel.load_program(str(checkpoint), str(file))
    previous = tfi.device()
    try:
        tfi.set_device(request.param)
        yield native
    finally:
        tfi.set_device(previous)


def test_mismatched_program(checkpoint, tfi, compiler, tmp_path):
    path = tmp_path / "mismatch.tfi"
    subprocess.run([compiler, checkpoint, "-o", path], check=True)
    program = json.loads(path.read_text())
    from indranet_hf.gemma4 import decoder
    definition = decoder(translate_config(text_config()))
    assert json.loads(definition.compile(checkpoint, compiler=compiler)) == program
    # Exchanging two identically shaped weights cannot be detected by shape checking.
    mapping = program["bindings"]
    a, b = ("blocks.0.attn." + key + "_proj.weight" for key in ("k", "v"))
    mapping[a], mapping[b] = mapping[b], mapping[a]
    path.write_text(json.dumps(program))
    with pytest.raises(ValueError, match="bindings"):
        tfi.TransformerModel.load_program(str(checkpoint), str(path))


def test_embedded_compile(checkpoint, compiled_decoder, tfi):
    model = compiled_decoder
    assert model.has_per_layer_inputs()
    assert [model.kv_source(i) for i in range(6)] == [0, 1, 2, 3, 2, 3]
    assert "blocks.4.attn.hook_v" not in model.hook_names()
    original = tfi.TransformerModel.load(str(checkpoint))
    tokens = TOKENS
    expected, cache = original.run_with_cache(tokens)
    sites = model.hook_names()
    assert set(sites) == cache.keys()
    actual, acts = model.run_with_cache(tokens, names=sites)
    np.testing.assert_array_equal(actual, expected)
    for name in sites:
        np.testing.assert_allclose(acts[name], cache[name], atol=3e-5, err_msg=name)
    kv = tfi.KVCache()
    for start, stop in ((0, 2), (2, 6), (6, 9), (9, 10)):
        out = model.forward_cached(tokens[start:stop], kv)
        np.testing.assert_allclose(out, expected[start:stop], atol=1e-5)
        assert len(kv) == stop
        for i in range(4):
            for k, read in (("k", kv.keys), ("v", kv.values)):
                np.testing.assert_allclose(read(i), cache[f"blocks.{i}.attn.hook_{k}"][:, :stop], atol=2e-5)
    np.testing.assert_array_equal(kv.keys(4), kv.keys(2))
    np.testing.assert_array_equal(kv.values(5), kv.values(3))
    for name in ("blocks.2.attn.hook_v", "blocks.1.hook_per_layer_input", "blocks.3.hook_per_layer_out"):
        edits = {name: lambda x, name: x * 0}
        edited = model.forward(tokens, hooks=edits)
        np.testing.assert_array_equal(edited, original.forward(tokens, hooks=edits))
        assert not np.allclose(edited, expected)


def test_restart(compiled_decoder):
    m = compiled_decoder
    source, side = "blocks.2.attn.hook_v", "blocks.5.hook_per_layer_input"
    names = m.restart_names(4)
    assert names[0] == "blocks.4.hook_resid_pre"
    assert set(names[1:]) == {f"blocks.{i}.attn.hook_{k}" for i in (2, 3) for k in ("k", "v")} | {
        "blocks.4.hook_per_layer_input", side}
    edits = {source: lambda x, n: x * .25, side: lambda x, n: x + .5}
    expected, state = m.run_with_cache(TOKENS, names=names, hooks=edits)
    kept = {n: x.copy() for n, x in state.items()}
    x = state[names[0]]
    np.testing.assert_allclose(m.forward_from(4, x, state=state), expected, atol=1e-5)
    np.testing.assert_allclose(m.forward_from(4, x, state=state, last_only=True), expected[-1:], atol=1e-5)
    replace = {side: lambda x, n: x * 0}
    np.testing.assert_allclose(m.forward_from(4, x, state, hooks=replace),
                               m.forward(TOKENS, hooks={**edits, **replace}), atol=1e-5)
    for name in names:
        np.testing.assert_array_equal(state[name], kept[name])
    for key in (side, source):
        for bad in (None, state[key][..., :-1], state[key][:-1]):
            incomplete = dict(state)
            if bad is None:
                del incomplete[key]
            else:
                incomplete[key] = np.ascontiguousarray(bad)
            with pytest.raises(ValueError, match=key):
                m.forward_from(4, x, incomplete, hooks={names[0]: lambda x, n: pytest.fail("ran before validation")})


@pytest.mark.parametrize("half", [False, True])
def test_batch_restart(checkpoint, compiled_decoder, tfi, half):
    m = tfi.TransformerModel.load(str(checkpoint), fp16=True) if half else compiled_decoder
    prefix = m.prefill([TOKENS[:2], TOKENS[:4]])
    suffixes = [TOKENS[2:6], TOKENS[6:9], TOKENS[4:]]
    opts = dict(prefix=prefix, prefix_of=[0, 0, 1], max_rows=7)
    names = m.restart_names(4)
    _, states = m.run_batch(suffixes, names=names, logits="none", **opts)
    inputs = [s[names[0]] for s in states]
    kept = [{k: v.copy() for k, v in s.items()} for s in states]
    pattern, final = "blocks.5.attn.hook_pattern", "hook_final"
    hooks = [{names[0]: tfi.Intervention("add", [.4] * m.d_model, positions=[3])},
             {pattern: tfi.Intervention.mask([(2, 5, 0, 1)])}, None]
    want, cache = m.run_batch(suffixes, logits="all", names=[pattern, final], hooks=hooks, **opts)
    queries = [[-1, 0, -1], [], [1]]
    got, selected = m.run_batch(inputs, start_layer=4, states=states, logits="all", hooks=hooks,
                                rows_by_name={pattern: queries, final: "last"}, **opts)
    for i, state in enumerate(states):
        np.testing.assert_allclose(got[i], want[i], atol=1e-5)
        np.testing.assert_allclose(selected[i][pattern], cache[i][pattern][:, queries[i]], atol=1e-5)
        np.testing.assert_allclose(selected[i][final], cache[i][final][-1:], atol=1e-5)
        for name in names:
            np.testing.assert_array_equal(state[name], kept[i][name])
    assert prefix.lengths == [2, 4]
    # Validate the last planner slice before invoking any hook on the first one.
    for key in ("blocks.3.attn.hook_v", "blocks.5.hook_per_layer_input"):
        incomplete = [*states[:-1], dict(states[-1])]
        del incomplete[-1][key]
        with pytest.raises(ValueError, match=key):
            m.run_batch(inputs, start_layer=4, states=incomplete, **opts,
                        hooks={final: lambda x, n: pytest.fail("ran before validation")})


@pytest.mark.parametrize("half", [False, True])
def test_speculative_restart(checkpoint, compiled_decoder, tfi, half):
    m = tfi.TransformerModel.load(str(checkpoint), fp16=True) if half else compiled_decoder
    residual, side = "blocks.4.hook_resid_pre", "blocks.5.hook_per_layer_input"

    def generate(k, changes):
        calls, stats = [], {}

        def edit(x, name):
            step = len(calls) // 2 + 1
            calls.append((name, x.copy()))
            if name == side:
                # On repair this hook must see the input before the predicted edit.
                x += .0625
            elif step in changes:
                x += .01

        hooks = {residual: edit, side: edit}
        result = tfi.generate(m, TOKENS, max_new_tokens=10, hooks=hooks, speculate=k, draft=m if k else None, stats=stats)
        return result, calls, stats

    for changes in ({7}, {3, 6, 7, 9}):
        expected, calls, _ = generate(0, changes)
        got, replay, stats = generate(3, changes)
        if changes == {7}:
            # After warmup the first proposal needs repair. A full token
            # replay would discard the two later proposals in this pass.
            assert stats["drafted"] == stats["accepted"] == stats["reruns"] == 3
        else:
            assert stats["drafted"] == stats["reruns"] == 0
        assert got == expected
        assert [n for n, _ in replay] == [n for n, _ in calls]
        for (_, x), (_, y) in zip(replay, calls):
            # Metal may accumulate the multi-row proposal and single-token replay in different orders.
            np.testing.assert_allclose(x, y, atol=.025 if half else 2e-5)


def test_decoder_gradients(compiled_decoder, tfi):
    model = compiled_decoder
    logits = model.forward(TOKENS)
    sites = ["hook_embed", "blocks.2.attn.hook_k", "blocks.4.hook_per_layer_input",
             "blocks.3.hook_per_layer_out", "blocks.1.hook_resid_post"]
    metric, grads = tfi.metric_gradients(model, TOKENS, -1, 7, 3, names=sites)
    assert metric == pytest.approx(logits[-1, 7] - logits[-1, 3], abs=1e-5)
    assert set(grads) == set(sites)
    for site in sites:
        norm = np.linalg.norm(grads[site])
        direction = grads[site] / norm

        def score(delta):
            out = model.forward(TOKENS, hooks={site: lambda x, key: x + delta * direction})
            return out[-1, 7] - out[-1, 3]

        numeric = (score(.001) - score(-.001)) / .002
        np.testing.assert_allclose(numeric, norm, atol=4e-4, rtol=2e-3, err_msg=site)


def test_integrated_attribution(compiled_decoder, tfi):
    model = compiled_decoder
    clean = TOKENS.copy()
    clean[1], clean[4] = 9, 7
    sites = [f"blocks.{i}.attn.hook_z" for i in range(6)]
    names = sites + ["hook_embed"]
    donor, base = [model.run_with_cache(ids, names=names)[1] for ids in (clean, TOKENS)]
    # Interpolate only the embedding. The side lookup retains the corrupted IDs.
    middle = (donor["hook_embed"] + base["hook_embed"]) * .5
    actual = tfi.patch(model, clean, TOKENS, "heads", -1, 7, 3, method="attribution", steps=2)
    expected = np.zeros((6, 4))
    for i, h in np.ndindex(expected.shape):
        site = sites[i]
        direction = donor[site][:, h] - base[site][:, h]

        def metric(delta):
            def shift(x, name):
                x[:, h] += delta * direction
            hooks = {site: shift, "hook_embed": lambda x, key: embedding}
            logits = model.forward(TOKENS, hooks=hooks)
            return logits[-1, 7] - logits[-1, 3]

        for embedding in (base["hook_embed"], middle):
            expected[i, h] += .5 * (metric(.002) - metric(-.002)) / .004
    np.testing.assert_allclose(actual["effect"], expected, atol=5e-4, rtol=2e-3)


def test_decoder_jacobian(compiled_decoder, tfi):
    model = compiled_decoder
    lens = tfi.fit_jacobian_lens(model, [TOKENS], layers=[0, 4], skip_first=2)
    # Stopping above the K/V producer still requires its forward activations.
    short = tfi.fit_jacobian_lens(model, [TOKENS], layers=[4], skip_first=2)
    np.testing.assert_allclose(short.jacobian(4), lens.jacobian(4), atol=1e-6)
    for i, j in ((0, 1), (0, 9), (4, 1), (4, 9)):
        def residual(delta):
            def shift(x, key):
                x[2:-1, j] += delta
            final = "blocks.5.hook_resid_post"
            _, cache = model.run_with_cache(TOKENS, hooks={f"blocks.{i}.hook_resid_post": shift}, names=[final])
            return cache[final][2:-1].mean(0, dtype=np.float64)

        numeric = (residual(.005) - residual(-.005)) / .01
        np.testing.assert_allclose(lens.jacobian(i)[:, j], numeric, atol=4e-4, rtol=2e-3)


def test_decoder_batch(compiled_decoder, tfi):
    model = compiled_decoder
    tokens = TOKENS
    lengths = [5, 1, 5]
    prefix = model.prefill([tokens[:5], tokens[:1]])
    suffixes = [tokens[5:], tokens[1:], tokens[5:8]]
    site = "blocks.4.attn.hook_pattern"
    # Sharing a prefix in a batch and reusing it later must both be read-only.
    for _ in range(2):
        logits, caches = model.run_batch(suffixes, prefix=prefix, prefix_of=[0, 1, 0], logits="all", names=[site])
        for i, n in enumerate(lengths):
            out, acts = model.run_with_cache(tokens[:n + len(suffixes[i])], names=[site])
            np.testing.assert_allclose(logits[i], out[n:], atol=1e-5)
            np.testing.assert_allclose(caches[i][site], acts[site][:, n:], atol=1e-5)
    hooks = {"blocks.4.hook_per_layer_out": lambda x, name: 0.25 * x}
    regular = tfi.generate(model, tokens, max_new_tokens=8, hooks=hooks)
    assert tfi.generate(model, tokens, max_new_tokens=8, hooks=hooks, speculate=3, draft=model) == regular
    prompts = [tokens, tokens[:4]]
    generated = tfi.generate_batch(model, prompts, max_new_tokens=4)
    for prompt, answer in zip(prompts, generated):
        assert answer == tfi.generate(model, prompt, max_new_tokens=4)
        for i, token in enumerate(answer):
            assert token == model.forward(prompt + answer[:i])[-1].argmax()


def test_decoder_analysis(compiled_decoder, tfi):
    model = compiled_decoder
    clean = [2, 4, 4, 37, 18, 26]
    corrupt = [2, 1, 4, 37, 9, 26]
    pos = 4

    def full(ids, hooks=None, names=()):
        return model.run_with_cache(ids, hooks=hooks, names=names)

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
def test_resident_patch(checkpoint, tfi, metal_device_available):
    if not metal_device_available:
        pytest.skip("needs a Metal device")
    clean = TOKENS
    corrupt = [2, 9, 4, 37, 9, 54, 27, 2, 20, 48]

    def effects(model):
        return tfi.patch(model, clean, corrupt, "resid_pre", -1, 7, 3)["effect"]

    previous, threads = tfi.device(), tfi.num_threads()
    key = "patching.batch_rows"
    try:
        tfi.set_device("cpu")
        model = tfi.TransformerModel.load(str(checkpoint))
        expected = effects(model)
        tfi.set_device("gpu")
        tfi.set_num_threads(2)
        # All layers join one pass. Later segments must preserve the live rows
        # of earlier producers, even when only the predictor survives the MLP.
        tfi.set_settings({key: 512})
        np.testing.assert_allclose(effects(model), expected, atol=2e-5)
        half = tfi.TransformerModel.load(str(checkpoint), fp16=True)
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


def test_gemma4_transformers(tfi, tmp_path, converter):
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
    model = tfi.TransformerModel.load(str(path))
    residuals = []
    for layer in ref.model.layers:
        layer.register_forward_hook(lambda mod, args, out: residuals.append(out))
    expected = ref(torch.tensor([TOKENS]), use_cache=False, output_attentions=True)
    out, cache = model.run_with_cache(TOKENS)

    def close(actual, target):
        np.testing.assert_allclose(actual, target, atol=1e-4 * max(np.abs(target).max(), 1e-6))

    close(out, expected.logits[0].detach().numpy())
    for i, residual in enumerate(residuals):
        close(cache[f"blocks.{i}.hook_resid_post"], residual[0].detach().numpy())
        close(cache[f"blocks.{i}.attn.hook_pattern"], expected.attentions[i][0].detach().numpy())
    sites = [f"blocks.{i}.hook_resid_post" for i in range(len(residuals))]
    metric = expected.logits[0, -1, 7] - expected.logits[0, -1, 3]
    reference = torch.autograd.grad(metric, residuals)
    _, native = tfi.metric_gradients(model, TOKENS, -1, 7, 3, names=sites)
    for site, gradient in zip(sites, reference):
        close(native[site], gradient[0].numpy())
