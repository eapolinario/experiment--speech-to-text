# Coding Conventions

## Core Sections (Required)

### 1) Naming Rules

| Item | Rule | Example | Evidence |
|------|------|---------|----------|
| Files | Lowercase snake_case | `src/main.py`, `tests/test_main.py` | [src/main.py](../../src/main.py), [tests/test_main.py](../../tests/test_main.py) |
| Functions/methods | Lowercase snake_case | `record_until_enter()`, `transcribe_segments()` | [src/main.py](../../src/main.py) |
| Types/interfaces | PascalCase dataclass | `DiarizationSegment` | [src/main.py](../../src/main.py) |
| Constants/env vars | Uppercase snake_case | `SAMPLE_RATE`, `ASR_MODEL`, `HF_TOKEN` | [src/main.py](../../src/main.py) |
| Private fields | Leading underscore | `self._pipeline` | [src/main.py](../../src/main.py) |

### 2) Formatting and Linting

- Formatter: `[TODO]` — no formatter configuration is present.
- Linter: `[TODO]` — no linter configuration is present.
- Visible style: standard Python indentation, explicit signatures, and small dataclass/function boundaries.
- Run commands: `just test`, `just test-cov`, and `uv run --python 3.14 pytest`.

### 3) Import and Module Conventions

- Import grouping: standard library, third-party, then direct project imports, with no package barrel exports.
- Test imports: `src.main`/`src.main` members are imported directly.
- Public exports: none; Python modules expose names directly.

### 4) Error and Logging Conventions

- Configuration failures: raise `RuntimeError` for missing `HF_TOKEN`, missing pipeline state, invalid sample rate, or no captured frames.
- Recording errors: `main()` catches `RuntimeError`, prints the message, and continues the REPL.
- Model/I/O exceptions: inference exceptions propagate rather than being converted into structured errors.
- Logging: status and transcript output use `print()`; no structured logger or metrics framework is configured.
- Sensitive data: tokens come from `.env`/environment and are not printed.

### 5) Testing Conventions

- Test files: `test_*.py` under `tests/`.
- Assertions: pytest `assert` statements and `unittest.mock` mocks.
- Audio isolation: `tests/conftest.py` replaces `sounddevice` before import.
- External isolation: pyannote and Transformers model loading are mocked; no secret-dependent test is required.
- Coverage expectation: `[TODO]` — no threshold is configured.

### 6) Evidence

- [src/main.py](../../src/main.py)
- [tests/test_main.py](../../tests/test_main.py)
- [tests/conftest.py](../../tests/conftest.py)
- [pyproject.toml](../../pyproject.toml)
