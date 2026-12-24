# indranet_hf: Hugging Face checkpoints for the engine

Convert a Hugging Face checkpoint to one IndraNet file. The converter uses NumPy
and optionally `huggingface_hub` for downloads. [Gemma 4 E4B](#gemma-4-e4b-text)
also uses the compiled `tfi` bindings to verify its MDL definition. From the
repository root, set `export PYTHONPATH="$PWD/python"`. To install
the package and Hub dependencies together use `python -m pip install -e "python[hf]"`.

```bash
python -m indranet_hf path/to/checkpoint model.safetensors           # a folder with config.json + *.safetensors
python -m indranet_hf Qwen/Qwen2.5-0.5B qwen.safetensors             # a Hub repo id (pip install huggingface_hub)
python -m indranet_hf path/to/checkpoint model-f16.safetensors --dtype float16
python -m indranet_hf path/to/checkpoint --config-only               # print config without writing an engine file
build/indra info model.safetensors
```

For Hub inputs, `--revision` accepts a branch, tag or commit. `--config-only`
checks configuration translation. Full conversion also validates tensor names,
shapes and biases. `--no-vocab` omits both the vocabulary and tokenizer, so
use `--tokens` for those files. The equivalent Python entry point is `convert`.

```python
from indranet_hf import convert, translate_config
summary = convert("path/to/checkpoint", "model.safetensors", dtype="auto")
```

To save a [transformer program](../../docs/models.md#transformer-program-files),
run the [offline compiler](../../docs/api.md#optional-offline-compiler) on
the converted `model.safetensors`. It reads the embedded configuration or
MDL graph. Keep that file with the program for inference.

## Supported models

| `model_type` | Models | Notes |
|---|---|---|
| `llama` | Llama 1/2/3.x, TinyLlama, SmolLM, ... | optional `attention_bias` / `mlp_bias` |
| `mistral` | Mistral 7B v0.x | sliding window |
| `qwen2` | Qwen1.5, Qwen2, Qwen2.5 | Q/K/V biases, optional sliding attention starting at zero-based `max_window_layers` |
| `qwen3` | Qwen3 (dense) | Per-head Q/K RMSNorm, optional sliding attention |
| `phi3` | Phi-3, Phi-3.5, Phi-4-mini | fused qkv and gate/up split; partial RoPE |
| `gemma` | Gemma 1 | `1 + w` norms, scaled embeddings, GeGLU |
| `gemma2` | Gemma 2 | plus sandwich norms, softcaps, alternating sliding layers |
| `gemma3_text` | Gemma 3 text models | plus q/k norms, local RoPE base on sliding layers, scaling on global ones |
| `gemma4`, `gemma4_text` | [Gemma 4 E4B text](#gemma-4-e4b-text) | Embedded MDL graph with shared KV and per-layer inputs |
| `gpt2` | GPT-2 | Conv1D weights transposed, fused qkv split |
| `gpt_neox` | Pythia, GPT-NeoX | per-head fused qkv, partial RoPE, parallel residual |

Check `config.json` for the exact `model_type`. The [family registry](families.py)
rejects unsupported types, including mixture-of-experts models, `gemma3`
multimodal checkpoints and Qwen3.5. Weights must be safetensors.
The converter rejects unrecognized weights and does not load `.bin` pickles.

RoPE scaling (`rope_scaling` / `rope_parameters`) carries over: `linear`, `dynamic`, `llama3`
(Llama 3.1+), `yarn` and `longrope` (Phi-3.5, Phi-4-mini, the 128K Phi-3 models). `dynamic` and
`longrope` change their frequencies past `original_max_position_embeddings` (4096 for Phi-3.5);
the engine computes them exactly up to that length and refuses longer sequences.

## Gemma 4 E4B text

The [decoder definition](gemma4.py) reads the text stack from
[Google's E4B-IT checkpoint](https://huggingface.co/google/gemma-4-E4B-it)
or a standalone `gemma4_text` export. The upstream download includes the full
checkpoint. Conversion drops the vision and audio towers, their adapters and
unused copies of shared K/V weights. An unknown text parameter fails conversion.

```bash
python -m pip install numpy huggingface_hub nanobind
make python PYTHON=python
export PYTHONPATH="$PWD/python"
python -m indranet_hf google/gemma-4-E4B-it gemma-4-e4b-it-text-fp16.safetensors --dtype float16
```

Run the [text and cache example](../../docs/mdl.md#gemma-4-e4b-text) with
`tfi.GraphModel.load`. It supports named captures, interventions and gradients.
For `indra`, `tfi.generate` and exact `tfi.patch`, compile the embedded graph
with [tfi_compile](../../docs/api.md#optional-offline-compiler). Pass the
result to `TransformerModel.load_program` or use `indra --program`.

```bash
build/compiler/tfi_compile gemma-4-e4b-it-text-fp16.safetensors -o gemma.tfi
build/indra info gemma-4-e4b-it-text-fp16.safetensors --program gemma.tfi --fp16
```

## What it writes

- **Model definition** — Gemma 4 E4B stores its graph as `tfi_program`. Other
  families use IndraNet's own `config`. Hugging Face's `config.json` alone
  doesn't describe the computation: part of it is in each family's modeling code, and that part is
  encoded here (`families.py`). Layers that differ (sliding window, RoPE base, rotated fraction or
  scaling) become `layer_overrides`. The original `config.json` is kept in the file's metadata as
  `hf_config`. Hub downloads record `hf_repo` and, when the snapshot path
  identifies the revision, `hf_commit`.
- **Writing:** the file is written under a temporary name next to the output and renamed when
  complete, so a failed or interrupted conversion leaves an earlier file there as it was.
- **Weights:** renamed to IndraNet's names, with fused matrices split and transposed ones turned
  round. Weight matrices keep the checkpoint's type by default (bf16 stays bf16), or take
  `--dtype float32|float16|bfloat16`; a matrix with a value outside the asked type's range stays
  float32, with a warning. Norm scales and biases are float32 (Gemma 1–3's `1 + w` is folded in
  there). A tied output matrix is stored once. Only one tensor is in memory at a time.
- **Layout:** the data and every matrix start on a 16 KiB boundary, with small `__padding<k>` U8
  tensors filling the gaps (safetensors allows no holes). The engine memory-maps the file and uses
  a matrix in place when it's stored in the type it keeps: F16 under `indra --fp16`, F32 otherwise.
  `--dtype float16` therefore gives the fastest, leanest `--fp16` loading; bf16 matrices are
  converted as they're read. Hugging Face's `safetensors` reads these files as they are, with the
  padding as extra tensors. Engines from before this layout don't know the padding and refuse the
  files.
- **Biases:** the config's `bias` names exactly the parts that have them: `true`, `false`, or a list
  such as Qwen2's `["qkv"]` (parts: `qkv`, `o`, `mlp`, `norm`). The engine requires those biases and
  refuses any other. A part that is only partly there (a q bias without k and v) is refused.
- **Tokenizer:** the parts of `tokenizer.json` the engine uses (normalizer, pre-tokenizer, BPE model,
  added tokens and post-processor). The stored post-processor controls special
  token insertion, including BOS. GPT-2's older `vocab.json` + `merges.txt` become the byte-level
  BPE tokenizer they describe. A tokenizer that uses something the engine doesn't implement (a
  Unigram or WordPiece model, NFKC) is left out, with a warning. `--text` then takes the longest
  vocabulary entry when one is available. For exact inputs, tokenize externally and pass IDs.
- **Vocabulary:** the token strings, decoded for display, so results print tokens as text.

## Tests

`python/tests/test_gemma4.py` covers the embedded loader, shared KV edits,
cached suffixes, proportional RoPE and offline compilation. With a release of
Transformers that includes Gemma 4, it also compares logits, attention,
residuals and parameter gradients on a small six-layer model.

`python/tests/test_hf.py`: unit tests (config translation for every family, older and newer config
keys, refusals, bf16 rounding against torch, vocabulary decoding), and golden tests that need
`transformers` and a C++ toolchain. Those build a tiny random model of each family with
transformers, save it in float32 and in bf16, convert it, and check the engine reproduces
transformers' logits and every layer's residual stream to 1e-4 relative, loading the bf16 files both
as float32 and with `--fp16`.

The tokenizer tests (same file) train a small tokenizer of every kind the engine implements with
Hugging Face's `tokenizers` library, store it as `convert` does, and check `indra tokenize` gives
`tokenizers`' ids on varied text, with and without special tokens.
