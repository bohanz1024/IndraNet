"""Shared native binding and optional compiler fixtures."""
import ctypes
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def tfi():
    if not all(map(shutil.which, ("make", "cmake", "c++"))) or importlib.util.find_spec("nanobind") is None:
        pytest.skip("needs make, CMake, a C++ compiler and nanobind")
    subprocess.run(["make", "-s", "-C", str(ROOT), "python", f"PYTHON={sys.executable}"], check=True,
                   stdout=subprocess.DEVNULL)
    import tfi
    return tfi


@pytest.fixture(scope="session")
def compiler():
    compiler = Path(os.environ.get("TFI_COMPILER", ROOT / "build" / "compiler" / "tfi_compile"))
    if "TFI_COMPILER" not in os.environ and not compiler.is_file():
        pytest.skip("build with TFI_BUILD_COMPILER=ON or set TFI_COMPILER")
    return compiler


@pytest.fixture(scope="session")
def metal_device_available() -> bool:
    """Whether this host has a Metal device, asked of Metal itself (not of the engine under test)."""
    if sys.platform != "darwin":
        return False
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    except OSError:
        return False
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    return bool(metal.MTLCreateSystemDefaultDevice())
