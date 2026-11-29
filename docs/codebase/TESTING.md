# Testing Patterns

## Core Sections (Required)

### 1) Test Stack and Commands

- Primary test framework: pytest `>=8`
- Assertion/mocking tools: pytest assertions plus `unittest.mock.MagicMock` and `patch`
- Commands:

```bash
just test
uv run pytest

just test-cov
uv run pytest --cov=src --cov-report=term-missing
```

- Current local result: 5 tests passed during repository validation. Coverage result: 53% for `src/main.py` (63/118 statements covered; 55 missed).

### 2) Test Layout

- Test file placement: dedicated `tests/` directory, not adjacent to source files.
- Naming convention: `test_main.py` and pytest-discovered `test_*.py` functions.
- Setup file: [tests/conftest.py](../../tests/conftest.py) runs before test collection and mocks `sounddevice` with `MagicMock` to prevent a PortAudio import requirement.

### 3) Test Scope Matrix

| Scope | Covered? | Typical target | Notes |
|-------|----------|----------------|-------|
| Unit | Yes | Segment filtering, text skipping, temporary WAV behavior | Uses mocked diarizer, ASR, inference, and audio source |
| Integration | Partial | Real WAV parameter writing and cleanup through `Diarizer.diarize()` | External models are mocked; no live microphone or Hugging Face integration |
| E2E | No | Full REPL record/diarize/transcribe flow | Requires real devices and model credentials |

### 4) Mocking and Isolation Strategy

- Main mocking approach: dependency injection by passed objects plus `MagicMock`/`patch` for diart classes and ASR.
- Audio isolation: [tests/conftest.py](../../tests/conftest.py) replaces `sounddevice` before [src/main.py](../../src/main.py) imports it.
- WAV isolation: tests use real temporary WAV files and validate real `wave` parameters, but replace `FileAudioSource` and `StreamingInference`.
- Cleanup guarantees: tests verify the temporary file is deleted after successful and failing inference.
- Common failure mode: tests depend on exact mocked call behavior; real model annotation timing is not covered.

### 5) Coverage and Quality Signals

- Coverage tool: pytest-cov `>=6`; command defined in [Justfile](../../Justfile).
- Coverage threshold: `[TODO]` — no threshold or `fail-under` setting is configured.
- Current reported coverage: 53% for `src/main.py`.
- Known gaps: no tests for `load_models()`, device selection, live recording, resampling, CLI loop, actual model loading/inference, or missing `HF_TOKEN` startup behavior.
- CI: none detected; no coverage gate or test workflow is present.

### 6) Evidence

- [pyproject.toml](../../pyproject.toml)
- [Justfile](../../Justfile)
- [tests/test_main.py](../../tests/test_main.py)
- [tests/conftest.py](../../tests/conftest.py)
