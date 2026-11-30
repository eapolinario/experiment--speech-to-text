# Testing Patterns

## Core Sections (Required)

### 1) Test Stack and Commands

- Primary framework: pytest `>=9.2,<10`; pytest-cov `>=7.1,<8`.
- Assertion/mocking: pytest assertions, `MagicMock`, `patch`, and pytest monkeypatch fixtures.
- Commands:

```bash
just test
uv run --python 3.14 pytest

just test-cov
uv run --python 3.14 pytest --cov=src --cov-report=term-missing
```

- Current local result: 17 tests pass under CPython 3.14.3 after adding cached-Hugging-Face-token coverage; coverage is 85% for `src/main.py`.

### 2) Test Layout

- Placement: dedicated `tests/` directory.
- Naming: `test_main.py` and pytest-discovered `test_*.py` functions.
- Setup: [tests/conftest.py](../../tests/conftest.py) replaces `sounddevice` before source import so tests need no live PortAudio device.

### 3) Test Scope Matrix

| Scope | Covered? | Typical target | Notes |
|-------|----------|----------------|-------|
| Unit | Yes | Segmentation filtering, language, device priority, recording, REPL recovery | Uses mocked model and audio dependencies |
| Integration | Partial | pyannote in-memory call shape and Whisper call shape | Pipeline and Whisper are mocked; one credentialed CPU real-model smoke test was run separately |
| E2E | No | Live microphone plus gated models | Requires a real device and Hugging Face credentials |

### 4) Mocking and Isolation Strategy

- `sounddevice` is replaced in `sys.modules` from [tests/conftest.py](../../tests/conftest.py).
- `Diarizer.load()` tests mock `Pipeline.from_pretrained` and `.to()`.
- `Diarizer.diarize()` tests pass an in-memory waveform dict to a mocked pipeline and inspect `DiarizeOutput`-compatible annotation iteration.
- Whisper/device/REPL behavior uses `MagicMock` and `patch`.
- Common gap: tests do not run live model weights or a real microphone; real CPU pipeline loading and inference have been smoke-tested separately.

### 5) Coverage and Quality Signals

- Coverage tool: pytest-cov 7.1; no threshold is configured.
- Current reported coverage: 85% for `src/main.py`.
- CI: `.github/workflows/tests.yml` runs Python 3.14 dependency sync, `uv pip check`, pytest, and coverage on Ubuntu.
- Remaining gaps: live microphone, CUDA/MPS, gated model download, and real Whisper output.

### 6) Evidence

- [pyproject.toml](../../pyproject.toml)
- [Justfile](../../Justfile)
- [.github/workflows/tests.yml](../../.github/workflows/tests.yml)
- [tests/test_main.py](../../tests/test_main.py)
- [tests/conftest.py](../../tests/conftest.py)
