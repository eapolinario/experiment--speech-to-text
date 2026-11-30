default: run

run:
    PYTHONPATH=. uv run --python 3.14 src/main.py

test:
    uv run --python 3.14 pytest

test-cov:
    uv run --python 3.14 pytest --cov=src --cov-report=term-missing

sync:
    uv sync --python 3.14 --all-groups

hf-login:
    uv run --python 3.14 hf auth login

hf-status:
    uv run --python 3.14 hf auth whoami
