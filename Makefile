# torch and lightgbm each ship a different OpenMP runtime (libomp); loading both in one
# process segfaults on macOS. Putting torch's lib dir on DYLD_LIBRARY_PATH at launch makes
# lightgbm load torch's libomp instead, so a single runtime is shared. dyld only reads the
# variable at launch, which is why it must be set here rather than inside Python.
TORCH_LIB := $(shell uv run python -c "import importlib.util, os; s = importlib.util.find_spec('torch'); print(os.path.join(os.path.dirname(s.origin), 'lib'))")
export DYLD_LIBRARY_PATH := $(TORCH_LIB):$(DYLD_LIBRARY_PATH)

.PHONY: install test demo lint format

install:
	uv sync

test:
	uv run pytest

demo:
	uv run scripts/run.py

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
