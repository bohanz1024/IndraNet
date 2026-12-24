"""Python bindings for IndraNet's C++ interpretability engine.

Install with ``python -m pip install .`` in the repository root. The build needs
CMake and a C++20 compiler. For a checkpoint exported by indranet or converted
by indranet_hf, the following example uses integer token IDs.

    import tfi

    model = tfi.TransformerModel.load("model.safetensors")
    clean = [5, 17, 3, 5, 17]
    corrupt = [5, 17, 8, 5, 17]
    site = "blocks.0.attn.hook_z"
    logits, cache = model.run_with_cache(clean, names=[site])
    head_dim = cache[site].shape[-1]
    ablate = tfi.Intervention.set_head(0, head_dim)
    edited = model.forward(clean, hooks={site: ablate})

    lens = tfi.lens_grid(model, clean)
    patch = tfi.patch(model, clean, corrupt, "resid_pre", pos=-1,
                      target=3, other=9, method="attribution")
    new_ids = tfi.generate(model, clean, max_new_tokens=3)

If you saved a program with ``tfi_compile``, use
``tfi.TransformerModel.load_program("model.safetensors", "model.tfi")``.
Both loaders accept ``fp16=True`` and work without MLIR at runtime.
For an embedded graph such as Gemma 4 E4B text, compile it first to use
the decoder API. For explicit state and gradients, load the checkpoint
with ``tfi.GraphModel.load("model.safetensors", fp16=True)`` and pass
``model.initial_state()`` on the first call.

Logits and activations are float32 NumPy arrays. Native passes release the
GIL and Python callbacks reacquire it. See docs/api.md for more examples.
"""
try:
    from ._tfi import (  # noqa: F401
        GraphModel, Intervention, JacobianLens, KVCache, ProbeModel, PromptCache, SparseModel, Tokenizer, TransformerModel,
        composition_random_baseline, composition_scores, decoder_program, device,
        direct_logit_attribution, direct_logit_attribution_batch, fit_jacobian_lens, generate, generate_batch,
        head_ablation, head_scores, head_weights, jacobian_lens, jacobian_token_vectors, lens_grid, logit_lens,
        logit_lens_batch, logit_metric, metric_gradients, next_token_loss, num_threads, ov_copying_scores, patch, patch_edges,
        read_metadata, reload_settings, reset_setting, set_device, set_num_threads, set_settings, setting, settings,
        settings_json, verify_graph_program,
    )
except ImportError as e:  # pragma: no cover - depends on the build
    raise ImportError(f"the tfi bindings are not built ({e}); run `pip install .` in the repository root, "
                      "or `make python` to build them in place (needs CMake and `pip install nanobind`)") from e

from . import mdl

__all__ = [
    "GraphModel", "Intervention", "JacobianLens", "KVCache", "ProbeModel", "PromptCache", "SparseModel", "Tokenizer",
    "TransformerModel", "composition_random_baseline", "composition_scores", "decoder_program", "device",
    "direct_logit_attribution",
    "direct_logit_attribution_batch", "fit_jacobian_lens",
    "generate", "generate_batch", "head_ablation", "head_scores", "head_weights", "jacobian_lens",
    "jacobian_token_vectors", "lens_grid", "logit_lens", "logit_lens_batch", "logit_metric", "metric_gradients",
    "next_token_loss", "num_threads", "ov_copying_scores", "patch", "patch_edges", "read_metadata", "reload_settings",
    "reset_setting", "set_device", "set_num_threads", "set_settings", "setting", "settings", "settings_json",
    "verify_graph_program", "mdl",
]
