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
def checkpoint(tmp_path, tfi):
    from indranet_hf.gemma4 import decoder
    config = dict(model_type="gemma4", text_config=text_config())
    (tmp_path / "config.json").write_text(json.dumps(config))
    graph = json.loads(decoder(translate_config(config)).text)
    rng = np.random.default_rng(2)
    weights = {}
    for v in graph["values"]:
        if v["op"] != "param":
            continue
        shape = tuple(v["shape"])
        x = rng.normal(0, .05, shape) if len(shape) == 2 else np.ones(shape)
        weights["model.language_model." + v["name"]] = ("F32", shape, lambda x=x: x)
    for key in ("audio_tower.a", "vision_tower.v", "embed_vision.w", "embed_audio.w",
                "language_model.layers.4.self_attn.k_proj.weight"):
        weights["model." + key] = ("F32", (1,), lambda: np.zeros(1))
    tensors.write(tmp_path / "model.safetensors", weights, {})
    path = tmp_path / "text.safetensors"
    summary = convert(tmp_path, path, dtype="float16")
    assert summary["tensors"] == len(weights) - 5
    return path


def test_text_only(checkpoint, tfi):
    model = tfi.GraphModel.load(str(checkpoint), fp16=True)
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


def test_embedded_compile(checkpoint, tfi, compiler, tmp_path):
    file = tmp_path / "decoder.tfi"
    subprocess.run([compiler, checkpoint, "-o", file], check=True)
    source, compiled = tfi.mdl.decoder(checkpoint), tfi.mdl.Program(file.read_text())
    original = source.bind(checkpoint)
    args, empty = inputs(), original.initial_state()
    expected, _, _ = original.forward(args, empty)
    actual, _, _ = compiled.bind(checkpoint).forward(args, empty)
    np.testing.assert_allclose(actual["logits"], expected["logits"], atol=1e-5)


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
    model = program.bind(path)
    args, state = inputs(), model.initial_state()
    residuals = []
    for layer in ref.model.layers:
        layer.register_forward_hook(lambda mod, args, out: residuals.append(out[0].detach().clone().numpy()))
    expected = ref(torch.tensor(args["tokens"][None]), use_cache=False, output_attentions=True)
    out, _, cache = model.forward(args, state, names=None)

    def close(actual, target):
        np.testing.assert_allclose(actual, target, atol=1e-4 * max(np.abs(target).max(), 1e-6))

    close(out["logits"], expected.logits[0].detach().numpy())
    for i, residual in enumerate(residuals):
        close(cache[f"blocks.{i}.hook_resid_post"], residual)
        close(cache[f"blocks.{i}.attn.hook_pattern"], expected.attentions[i][0].detach().numpy())
    seed = torch.randn_like(expected.logits)
    expected.logits.backward(seed)
    grads = model.gradients(args, {"logits": seed[0].numpy()}, state)
    for key, param in ref.model.named_parameters():
        if param.grad is not None:
            close(grads[key], param.grad.numpy())
