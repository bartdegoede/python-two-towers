"""Make PyTorch and LightGBM share one OpenMP runtime on macOS.

torch ships its own ``libomp.dylib`` while lightgbm resolves ``libomp.dylib`` from
Homebrew — two distinct LLVM OpenMP runtimes in one process, which segfaults when both
do parallel work. We force lightgbm to load torch's libomp by putting torch's lib dir on
``DYLD_LIBRARY_PATH`` (which dyld honours for the leaf name ``libomp.dylib``). dyld only
reads that variable at launch, so we set it and re-exec the process exactly once.

Call ``ensure_single_openmp()`` at the very top of any entry point (before importing torch
or lightgbm). It is a no-op off macOS, when torch is absent, or after the re-exec.
"""

import importlib.util
import os
import sys


def ensure_single_openmp() -> None:
    if sys.platform != "darwin":
        return
    spec = importlib.util.find_spec("torch")  # locate, do not import (no libomp load)
    if spec is None or spec.origin is None:
        return
    torch_lib = os.path.join(os.path.dirname(spec.origin), "lib")
    if not os.path.isdir(torch_lib):
        return
    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    if torch_lib in current.split(":"):
        return  # already set (e.g. after our re-exec) — avoid an exec loop
    os.environ["DYLD_LIBRARY_PATH"] = torch_lib + (":" + current if current else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
