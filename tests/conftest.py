"""Pytest setup shared by all tests.

On macOS, torch and lightgbm load different OpenMP runtimes (libomp); running both in one
process segfaults. The fix is to put torch's lib dir on DYLD_LIBRARY_PATH *at launch* so a
single runtime is shared — see the Makefile. dyld snapshots the variable at process start,
so it cannot be set from here. Instead we fail fast with a clear message (rather than a
mysterious segfault) if the suite is launched without it.
"""

import importlib.util
import os
import sys


def _check_single_openmp() -> None:
    if sys.platform != "darwin":
        return
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return
    torch_lib = os.path.join(os.path.dirname(spec.origin), "lib")
    if torch_lib not in os.environ.get("DYLD_LIBRARY_PATH", "").split(":"):
        raise RuntimeError(
            "Run the tests with `make test` on macOS. Launching `uv run pytest` directly "
            "lets torch and lightgbm load separate OpenMP runtimes, which segfaults. "
            "`make test` sets DYLD_LIBRARY_PATH so they share one. See the README."
        )


_check_single_openmp()
