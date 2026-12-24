"""Compile a weight schema at export time. Shared by the PyTorch and NumPy exporters."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path


def compiler_path() -> str:
    if "TFI_COMPILER" in os.environ:
        return os.environ["TFI_COMPILER"]
    root = Path(__file__).resolve().parent.parent
    local = root / "build/tfi_compile"
    if local.is_file() and (root / "compiler/TFI.td").is_file():
        return str(local)
    return shutil.which("tfi_compile") or "tfi_compile"


@lru_cache(maxsize=16)
def _compile(tool: str, schema: str) -> str:
    try:
        result = subprocess.run([tool, "--schema", "-o", "-"], input=schema, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except FileNotFoundError as e:
        raise RuntimeError("Export requires tfi_compile. Build it with 'make build/tfi_compile' "
                           "or set TFI_COMPILER to its path.") from e
    except subprocess.CalledProcessError as e:
        raise ValueError(e.stderr.strip() or "TFI compilation failed") from e
    return result.stdout.strip()


def compile_program(config: dict, shapes: dict) -> str:
    """Reuse one MLIR program for repeated exports of the same model structure."""
    schema = {"config": json.dumps(config, allow_nan=False, sort_keys=True), "weights": shapes}
    return _compile(compiler_path(), json.dumps(schema, allow_nan=False, sort_keys=True, separators=(",", ":")))
