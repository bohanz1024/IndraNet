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
    for change in ("name", "eps", "output", "state", "shape", "forward_ref", "op"):
        data = json.loads(source.text)
        node = next(v for v in data["values"] if v["op"] == "normalize")
        if change == "name":
            node["name"] = "custom_intermediate"
        elif change == "eps":
            node["attrs"]["eps"] = 0.001
        elif change == "output":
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


def test_implicit_mlp_width(tfi, compiler, tmp_path):
    from examples.mdl_decoder import decoder
    checkpoint, path = tmp_path / "implicit.safetensors", tmp_path / "implicit.tfi"
    cfg = ModelConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=2)
    export_model(DecoderLM(cfg), checkpoint)
    # The exported config leaves d_mlp unset. MDL specifies the resolved width.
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
