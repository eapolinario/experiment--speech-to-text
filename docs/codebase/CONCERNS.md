# Codebase Concerns

## Core Sections (Required)

### 1) Top Risks (Prioritized)

| Severity | Concern | Evidence | Impact | Suggested action |
|----------|---------|----------|--------|------------------|
| High | The project name, Nix description, and runtime behavior disagree: metadata says text-to-speech while the app is a microphone speech-to-text/diarization REPL | [pyproject.toml](../../pyproject.toml), [flake.nix](../../flake.nix), [README.md](../../README.md), [src/main.py](../../src/main.py) | Confusing package identity and onboarding | Decide the canonical project purpose, then rename or update metadata consistently |
| Medium | NumPy is used directly but not declared as a direct dependency | [src/main.py](../../src/main.py), [pyproject.toml](../../pyproject.toml) | Dependency resolution could break if transitive packages change | Add an explicit `numpy` constraint if it is intentionally a direct runtime dependency |
| Medium | No CI workflow or automated coverage gate | `.github/` and CI configs are absent; [Justfile](../../Justfile) | Regressions are not automatically checked | Add test/coverage automation for supported Linux/macOS environments |
| Medium | Full recording remains in memory and ASR inference is sequential across all speaker turns | [src/main.py](../../src/main.py) | Memory use and processing time grow with recording length and number of turns | Track memory/performance targets and consider bounded processing/batching only if product requirements justify it |
| Medium | Fixed Portuguese transcription language and fixed model IDs limit general use | [src/main.py](../../src/main.py), [README.md](../../README.md) | The app will not adapt to another language or approved model without code changes | Decide whether language/model configuration belongs in env vars or CLI options |

### 2) Technical Debt

| Debt item | Why it exists | Where | Risk if ignored | Suggested fix |
|-----------|---------------|-------|-----------------|---------------|
| One module owns nearly every responsibility | It is a small experiment with a fast implementation path | [src/main.py](../../src/main.py) | Local changes affect startup, I/O, models, and CLI together | Split only if project scope grows; otherwise document module boundaries explicitly |
| No linter or formatter configuration | Not currently configured | Repository root / [pyproject.toml](../../pyproject.toml) | Style and static issues can drift | Add a standard formatter/linter and test commands when maintainership expands |
| No `.env.example` | Setup is described in README and local `.env` is ignored | [README.md](../../README.md), [.gitignore](../../.gitignore) | New developers may not know all required variables | Add a redacted environment template |
| README/runtime model names may differ | Documentation and code describe model access at different levels | [README.md](../../README.md), [src/main.py](../../src/main.py) | Operators may request or expect the wrong Hugging Face repositories | Verify and align model documentation with runtime configuration |
| Real-model and hardware paths are untested | Tests isolate external audio and diart dependencies | [tests/test_main.py](../../tests/test_main.py), [tests/conftest.py](../../tests/conftest.py) | CUDA/MPS/CPU, microphone, and gated-model failures may reach production unnoticed | Add a credentialed smoke-test checklist or opt-in integration tests |

### 3) Security Concerns

| Risk | OWASP category (if applicable) | Evidence | Current mitigation | Gap |
|------|--------------------------------|----------|-----------------|-----|
| Hugging Face token exposure | N/A (secret handling) | [src/main.py](../../src/main.py), [.gitignore](../../.gitignore) | `.env` is ignored and token is not logged by project code | No `.env.example`, rotation process, or secret-validation guidance |
| Model supply-chain risk | N/A | Runtime downloads from Hugging Face | Hugging Face Hub is the expected source | No pinned model revisions or artifact verification |
| Malicious or corrupted audio/model input | N/A | Local microphone only | No network-facing input is accepted | No explicit safety limits or resource checks beyond a 100 ms turn threshold |

### 4) Performance and Scaling Concerns

| Concern | Evidence | Current symptom | Scaling risk | Suggested improvement |
|---------|----------|-----------------|-------------|---------------------|
| Long recordings retain all float32 samples | [src/main.py](../../src/main.py) | Current memory grows with microphone duration | Longer sessions increase RAM and resampled tensor memory | Add a recording limit or maintain explicit memory-budget behavior |
| Resampling allocates a new PyTorch tensor and NumPy array | [src/main.py](../../src/main.py) | Extra transient allocations for non-16 kHz devices | 1:1 and device-dependent resampling can spike memory | Accept a 16 kHz microphone stream when supported or benchmark resampling |
| Whisper runs once per detected speaker turn | [src/main.py](../../src/main.py) | Processing time is proportional to turn count | Many turns increase latency | No batching is evident; [ASK USER] whether near-real-time latency is a requirement |
| Diarizer temp WAV is written in chunks but diarization still needs a full source file | [src/main.py](../../src/main.py) | Disk use grows with recording length | Large recordings create large temporary files | Document storage limits; retain chunked conversion for memory control |

### 5) Fragile/High-Churn Areas

| Area | Why fragile | Churn signal | Safe change strategy |
|------|-------------|--------------|----------------------|
| [src/main.py](../../src/main.py) | It combines audio, model, CLI, and cleanup behavior | Repository has recent diarization and OOM fixes in history | Make focused changes and run the five tests plus real-device smoke tests |
| [tests/test_main.py](../../tests/test_main.py) | It validates temporary-resource behavior and mocked integrations | Test suite expanded around diarization cleanup and chunked WAV writes | Add one focused test for each edge case instead of broad rewrites |

The repository scan found no high-churn files in the 90-day window, but recent git history shows active evolution in `src/main.py` and its tests.

### 6) `[ASK USER]` Questions

1. [ASK USER] Should `experiment-text-to-speech` and the Nix description be renamed to match that this repository performs speech-to-text and speaker diarization?
2. [ASK USER] Should Whisper transcription remain fixed to Portuguese, or become configurable for English and/or multiple languages?
3. [ASK USER] Is the Windows exclusion in [pyproject.toml](../../pyproject.toml) intentional, or should support include Windows in the future?
4. [ASK USER] Is this repository only an experiment, or should it grow toward a reliable CLI/product with CI, integration smoke tests, and a persistent language/model configuration?

### 7) Evidence

- [docs/codebase/.codebase-scan.txt](.codebase-scan.txt)
- [src/main.py](../../src/main.py)
- [pyproject.toml](../../pyproject.toml)
- [tests/test_main.py](../../tests/test_main.py)
- [README.md](../../README.md)
