# Coding Conventions

## Core Sections (Required)

### 1) Naming Rules

| Item | Rule | Example | Evidence |
|------|------|---------|----------|
| Files | Lowercase with underscores in Python source/tests | `src/main.py`, `tests/test_main.py` | [src/main.py](../../src/main.py), [tests/test_main.py](../../tests/test_main.py) |
| Functions/methods | Lowercase snake_case | `record_until_enter()`, `transcribe_segments()` | [src/main.py](../../src/main.py) |
| Types/interfaces | PascalCase dataclass | `DiarizationSegment` | [src/main.py](../../src/main.py) |
| Constants/env vars | Uppercase snake_case | `SAMPLE_RATE`, `ASR_MODEL`, `HF_TOKEN` | [src/main.py](../../src/main.py) |
| Private fields/constants | Leading underscore | `self._pipeline`, `Diarizer._WAV_CHUNK` | [src/main.py](../../src/main.py), [tests/test_main.py](../../tests/test_main.py) |

### 2) Formatting and Linting

- Formatter: `[TODO]` — no formatter configuration is present.
- Linter: `[TODO]` — no linter configuration is present.
- Most relevant visible style: standard Python indentation, blank-line-separated imports, and explicit type hints on many function signatures.
- Run commands: formatting/linting commands are not provided. Tests run through `just test` or `uv run pytest`.

### 3) Import and Module Conventions

- Import grouping/order: standard library imports first, blank line, third-party imports, with no project barrel modules.
- Alias vs relative import policy: tests import the application as `from src.main import ...`; no aliasing or relative package imports are configured.
- Public exports/barrel policy: none. Modules expose Python names directly.

### 4) Error and Logging Conventions

- Error strategy: startup configuration failures raise `RuntimeError`; missing loaded diarizer state raises `RuntimeError` in `Diarizer.diarize()`.
- External and I/O failures: temporary WAV cleanup suppresses only `OSError`; inference exceptions propagate to the caller.
- REPL exits: `EOFError` and `KeyboardInterrupt` end the loop cleanly; `quit` and `exit` are recognized commands.
- Logging style: no structured logging framework. Status and transcript output use `print()`.
- Sensitive-data redaction: no credential logging is visible; `HF_TOKEN` is read through the environment and not printed.

### 5) Testing Conventions

- Test file naming/location: test modules use `test_*.py` under `tests/`.
- Test assertions: plain pytest `assert` statements.
- Mocking: `unittest.mock.MagicMock`, `patch`, and pytest fixtures are used. [tests/conftest.py](../../tests/conftest.py) replaces `sounddevice` in `sys.modules` so tests do not require PortAudio.
- Coverage expectation: `[TODO]` — no threshold is configured; coverage is reported through `just test-cov` and pytest-cov.

### 6) Evidence

- [src/main.py](../../src/main.py)
- [tests/test_main.py](../../tests/test_main.py)
- [tests/conftest.py](../../tests/conftest.py)
- [pyproject.toml](../../pyproject.toml)
