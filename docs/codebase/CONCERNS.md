# Codebase Concerns

## Core Sections (Required)

### 1) Top Risks (Prioritized)

| Severity | Concern | Evidence | Impact | Suggested action |
|----------|---------|----------|--------|------------------|
| Medium | Full recordings remain in memory | [src/main.py](../../src/main.py) | RAM use grows with recording length | Add explicit limits or benchmark memory before real-time use |
| Medium | Whisper runs once per detected turn | [src/main.py](../../src/main.py) | Latency grows with turn count | Decide whether batch or streaming ASR is required |
| Medium | Live CUDA/MPS/microphone paths are not automated in CI | [tests/test_main.py](../../tests/test_main.py), [.github/workflows/tests.yml](../../.github/workflows/tests.yml) | Hardware-specific regressions may reach users | Add an opt-in credentialed/device smoke-test workflow |
| Medium | Model revisions are not pinned | [src/main.py](../../src/main.py), [pyproject.toml](../../pyproject.toml) | Model behavior or assets may change | Pin approved Hugging Face revisions after validating the model |
| Low | No linter or formatter | [pyproject.toml](../../pyproject.toml) | Style drift or static issues | Add one formatter/linter and a CI check if maintainership expands |

### 2) Technical Debt

| Debt item | Where | Risk | Suggested fix |
|-----------|-------|------|---------------|
| One module owns CLI, capture, diarization, ASR, and startup | [src/main.py](../../src/main.py) | Broad impact from focused changes | Split only if repository scope grows |
| Fixed/optional language string is not validated against supported languages | [src/main.py](../../src/main.py) | Unsupported values cause model errors | Add supported-language validation or user-facing configuration validation |
| No persistent configuration beyond `.env` | [src/main.py](../../src/main.py), [.env.example](../../.env.example) | Configuration remains limited | Add CLI options or a config module if product use expands |

### 3) Security Concerns

| Risk | Evidence | Current mitigation | Gap |
|------|----------|--------------------|-----|
| Hugging Face token exposure | [src/main.py](../../src/main.py), [.gitignore](../../.gitignore) | `.env` is ignored, tokens may remain in the Hugging Face CLI cache, and token values are not printed | Add stronger local setup/rotation guidance |
| Model supply-chain risk | Runtime model downloads | Gated Hugging Face checkpoint use | No revision pinning or artifact checksum policy |
| Audio privacy | Raw microphone audio stays process-local | No network or persistence code exists | Document retention; none is currently written to disk by the app |

### 4) Performance and Scaling Concerns

| Concern | Evidence | Scaling risk | Suggested improvement |
|---------|----------|--------------|---------------------|
| Full NumPy/Torch waveform remains resident | [src/main.py](../../src/main.py) | Long recordings increase RAM | Set limits or stream where pyannote supports it safely |
| Resampling allocates temporary tensors | [src/main.py](../../src/main.py) | Extra transient memory on non-16 kHz devices | Benchmark and prefer native 16 kHz input when supported |
| Sequential ASR calls | [src/main.py](../../src/main.py) | Latency grows with turn count | Profile and batch only if product requirements justify it |

### 5) Fragile/High-Churn Areas

| Area | Why fragile | Safe change strategy |
|------|-------------|----------------------|
| [src/main.py](../../src/main.py) | Combines startup, hardware, capture, model, and CLI behavior | Make focused edits and run unit plus real CPU/device smoke tests |
| [tests/test_main.py](../../tests/test_main.py) | Covers model mocks and edge cases | Add one test per new contract; keep external devices mocked |
| [pyproject.toml](../../pyproject.toml), [uv.lock](../../uv.lock) | Native ML stacks are coupled | Upgrade by compatibility lane, not package-by-package |

The repository scan reports active recent churn in `src/main.py`, `tests/test_main.py`, and migration configuration files.

### 6) `[ASK USER]` Questions

1. [ASK USER] Should `TRANSCRIPTION_LANGUAGE` remain configurable or be replaced by automatic language detection?
2. [ASK USER] Is Windows support a future requirement, or should Linux/macOS remain the supported platform matrix?
3. [ASK USER] Should model revisions be pinned to specific Hugging Face commits for reproducibility?
4. [ASK USER] Is this repository an experiment or should it become a maintained CLI with real-device smoke tests?

### 7) Evidence

- [docs/codebase/.codebase-scan.txt](.codebase-scan.txt)
- [src/main.py](../../src/main.py)
- [pyproject.toml](../../pyproject.toml)
- [tests/test_main.py](../../tests/test_main.py)
- [README.md](../../README.md)
