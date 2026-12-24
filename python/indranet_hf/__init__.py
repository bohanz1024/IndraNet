"""Convert Hugging Face checkpoints into IndraNet model files for the tfi engine.

Local conversion uses NumPy and tfi_compile. Gemma 4 E4B text also needs the compiled tfi bindings.
Use huggingface_hub for downloads. From the repository root:

    python -m indranet_hf path/to/hf-folder model.safetensors      # or a Hub repo id
    build/indra info model.safetensors

or from Python:

    from indranet_hf import convert
    convert("path/to/hf-folder", "model.safetensors", dtype="auto")

See SUPPORTED_MODEL_TYPES for the registry. Gemma 4 text files load with
``tfi.TransformerModel.load``. Unsupported architectures raise ``Unsupported``.
"""
from .convert import convert, translate_config
from .families import FAMILIES, Unsupported

SUPPORTED_MODEL_TYPES = tuple(sorted(FAMILIES))

__all__ = ["convert", "translate_config", "Unsupported", "SUPPORTED_MODEL_TYPES"]
