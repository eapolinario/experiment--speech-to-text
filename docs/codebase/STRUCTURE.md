# Codebase Structure

## Core Sections (Required)

### 1) Top-Level Map

| Path | Purpose | Evidence |
|------|---------|----------|
| `src/` | Application source code | [src/main.py](../../src/main.py) |
| `tests/` | pytest unit tests and test-only audio isolation | [tests/test_main.py](../../tests/test_main.py), [tests/conftest.py](../../tests/conftest.py) |
| `.github/workflows/` | GitHub Actions test and coverage CI | [.github/workflows/tests.yml](../../.github/workflows/tests.yml) |
| `docs/codebase/` | Repository codebase documentation | [docs/codebase/STACK.md](STACK.md) |
| `flake.nix`, `flake.lock` | Nix tooling shell and locked Nix inputs | [flake.nix](../../flake.nix), [flake.lock](../../flake.lock) |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python 3.14, dependencies, and lock | [pyproject.toml](../../pyproject.toml), [uv.lock](../../uv.lock), [.python-version](../../.python-version) |
| `Justfile` | Developer commands | [Justfile](../../Justfile) |
| `README.md` | Setup and usage documentation | [README.md](../../README.md) |

### 2) Entry Points

- Main runtime entry: [src/main.py](../../src/main.py), executed by `just run` or `uv run --python 3.14 src/main.py`.
- Secondary entry points: pytest test modules only.
- Entry selection: the `Justfile` default recipe is `run`; `src/main.py` guards `main()` with `if __name__ == "__main__"`.

### 3) Module Boundaries

| Boundary | What belongs here | What must not be here | Evidence |
|----------|-------------------|-----------------------|----------|
| `DiarizationSegment` / `Diarizer` | pyannote pipeline loading and speaker-turn conversion | Microphone UI or Whisper prompt handling | [src/main.py](../../src/main.py) |
| `load_models()` / `transcribe_segments()` | Model initialization and turn transcription | REPL command parsing or low-level capture | [src/main.py](../../src/main.py) |
| `record_until_enter()` | Microphone capture and 16 kHz resampling | Speaker segmentation or transcript formatting | [src/main.py](../../src/main.py) |
| `main()` | Environment checks, REPL loop, and output | Low-level model and capture implementation | [src/main.py](../../src/main.py) |

These boundaries remain functions/classes in one source module; there are no subpackages enforcing them.

### 4) Naming and Organization Rules

- File naming: lowercase snake_case, for example `src/main.py` and `tests/test_main.py`.
- Directory organization: source and tests are separated; application logic is not split into feature or layer packages.
- Python names: lower snake_case functions/variables, upper snake_case constants, PascalCase dataclass types, and leading underscores for private fields.
- Imports: third-party imports and direct `src.main` test imports; no alias or barrel configuration exists.

### 5) Evidence

- [src/main.py](../../src/main.py)
- [tests/test_main.py](../../tests/test_main.py)
- [Justfile](../../Justfile)
- [pyproject.toml](../../pyproject.toml)
