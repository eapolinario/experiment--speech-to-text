# Codebase Structure

## Core Sections (Required)

### 1) Top-Level Map

| Path | Purpose | Evidence |
|------|---------|----------|
| `src/` | Application source code | [src/main.py](../../src/main.py) |
| `tests/` | pytest unit tests and test-only audio-device isolation | [tests/test_main.py](../../tests/test_main.py), [tests/conftest.py](../../tests/conftest.py) |
| `docs/codebase/` | Generated codebase documentation for this repository | [docs/codebase/STACK.md](STACK.md) |
| `flake.nix`, `flake.lock` | Nix development shell and locked inputs | [flake.nix](../../flake.nix), [flake.lock](../../flake.lock) |
| `pyproject.toml`, `uv.lock` | Python requirements, test config, and resolved dependency lock | [pyproject.toml](../../pyproject.toml), [uv.lock](../../uv.lock) |
| `Justfile` | Developer commands | [Justfile](../../Justfile) |
| `README.md` | Setup and usage documentation | [README.md](../../README.md) |

### 2) Entry Points

- Main runtime entry: [src/main.py](../../src/main.py), executed through `just run` or directly with `uv run src/main.py`.
- Secondary entry points: none. Tests are invoked separately through pytest.
- How entry is selected: the `Justfile`'s default recipe is `run`; `src/main.py` guards `main()` with `if __name__ == "__main__"`.

### 3) Module Boundaries

| Boundary | What belongs here | What must not be here | Evidence |
|----------|-------------------|-----------------------|----------|
| `DiarizationSegment` / `Diarizer` | Speaker-turn data and pyannote/diart integration | Microphone UI and Whisper orchestration | [src/main.py](../../src/main.py) |
| `load_models()` / `transcribe_segments()` | Model initialization and segment transcription | REPL command parsing and process startup | [src/main.py](../../src/main.py) |
| `record_until_enter()` | Microphone capture and resampling | Speaker identity or transcript formatting | [src/main.py](../../src/main.py) |
| `main()` | Environment checks, REPL loop, and user-facing output | Low-level audio I/O implementation | [src/main.py](../../src/main.py) |

The codebase does not enforce these boundaries as separate files or packages; they are only classes and functions in one module.

### 4) Naming and Organization Rules

- File naming pattern: lowercase snake_case Python file names, for example `src/main.py` and `tests/test_main.py`.
- Directory organization pattern: source and tests are separated; application logic is not organized by feature subpackages or layers.
- Function and variable convention: lowercase snake_case functions and variables; constants use uppercase snake_case; private instance members use leading underscores (`self._pipeline`, `self._WAV_CHUNK`).
- Import aliasing: no path aliases or barrel modules are configured. Imports use the `src.main` test path or third-party package names directly.

### 5) Evidence

- [src/main.py](../../src/main.py)
- [tests/test_main.py](../../tests/test_main.py)
- [Justfile](../../Justfile)
- [pyproject.toml](../../pyproject.toml)
