"""Compile MDL at export time. Shared by the PyTorch and NumPy exporters."""
from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from . import mdl
from .decoder import decoder


def compiler_path() -> str:
    if "TFI_COMPILER" in os.environ:
        return os.environ["TFI_COMPILER"]
    root = Path(__file__).resolve().parents[2]
    local = root / "build/tfi_compile"
    if local.is_file() and (root / "compiler/TFI.td").is_file():
        return str(local)
    return shutil.which("tfi_compile") or "tfi_compile"


@lru_cache(maxsize=16)
def _compile(tool: str, definition: mdl.Definition, limit: int) -> str:
    try:
        return definition.compile(compiler=tool, max_seq_len=limit).strip()
    except FileNotFoundError as e:
        raise RuntimeError("Export requires tfi_compile. Build it with 'make build/tfi_compile' "
                           "or set TFI_COMPILER to its path.") from e
    except subprocess.CalledProcessError as e:
        raise ValueError("Failed to compile the MDL decoder") from e


def compile_program(definition: mdl.Definition, limit: int, shapes: dict) -> str:
    """Check every export, including cache hits. Only the definition goes to the compiler."""
    params = definition.parameters()
    for name, expected in params.items():
        if name not in shapes or tuple(shapes[name]) != expected:
            raise ValueError(f"{name} has shape {shapes.get(name)}, expected {expected}")
    if len(shapes) != len(params):
        raise ValueError(f"undeclared parameters: {sorted(shapes.keys() - params.keys())}")
    return _compile(compiler_path(), definition, limit)
