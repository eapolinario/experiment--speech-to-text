# Technology Stack

## Core Sections (Required)

### 1) Runtime Summary

| Area | Value | Evidence |
|------|-------|----------|
| Primary language | Python | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| Runtime + version | CPython 3.14; `>=3.14,<3.15` | [.python-version](../../.python-version), [pyproject.toml](../../pyproject.toml) |
| Python management | `uv` manages a managed CPython 3.14 interpreter | [flake.nix](../../flake.nix), [Justfile](../../Justfile), [.python-version](../../.python-version) |
| Package manager / lock | `uv` with `uv.lock` | [pyproject.toml](../../pyproject.toml), [uv.lock](../../uv.lock) |
| Module/build system | Single-module Python REPL; no package build step | [Justfile](../../Justfile), [src/main.py](../../src/main.py) |
| Development shell | Nix flakes provide `uv`, `just`, and PortAudio | [flake.nix](../../flake.nix), [.envrc](../../.envrc) |

### 2) Production Frameworks and Dependencies

| Dependency | Constraint | Role | Evidence |
|------------|------------|------|----------|
| `torch` | `>=2.15,<2.16` | Tensor processing, resampling, device placement, model execution | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `torchcodec` | `>=0.17,<0.18` | PyTorch audio decoding required by the pyannote 4 stack | [pyproject.toml](../../pyproject.toml), [uv.lock](../../uv.lock) |
| `pyannote-audio` | `>=4.1,<5` | Full-recording speaker diarization pipeline | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `transformers` | `>=5.24,<6` | Whisper automatic-speech-recognition pipeline | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `huggingface-hub` | `>=2.5,<3` | Gated model authentication and downloads | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `numpy` | `>=2.5,<3` | Audio arrays and numeric processing | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `sounddevice` | `>=0.5.6,<0.6` | Live microphone capture through PortAudio | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `python-dotenv` | `>=1.2.4,<2` | Loads `.env` configuration | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |

### 3) Development Toolchain

| Tool | Purpose | Evidence |
|------|---------|----------|
| `pytest` | Unit test runner | [pyproject.toml](../../pyproject.toml), [Justfile](../../Justfile) |
| `pytest-cov` | Coverage reporting | [pyproject.toml](../../pyproject.toml), [Justfile](../../Justfile) |
| Nix flake / direnv | Reproducible tooling shell | [flake.nix](../../flake.nix), [.envrc](../../.envrc) |
| `Just` | Run, test, coverage, and sync commands | [Justfile](../../Justfile) |
| PortAudio | Native microphone library | [flake.nix](../../flake.nix) |

No linter or formatter configuration is present.

### 4) Key Commands

```bash
# Enter the Nix shell; uv is configured for Python 3.14
nix develop

# Install/update dependencies
just sync

# Run the REPL
just run

# Run tests
just test

# Run coverage
just test-cov

# Authenticate with Hugging Face
just hf-login
just hf-status
```

### 5) Environment and Config

- Config sources: [.python-version](../../.python-version), [pyproject.toml](../../pyproject.toml), [flake.nix](../../flake.nix), [.env.example](../../.env.example), and [.envrc](../../.envrc).
- Authentication: `HF_TOKEN` is optional in `.env`; if absent, the app uses the Hugging Face CLI cache. `just hf-login` creates the cache entry, and `just hf-status` checks the active account. `TRANSCRIPTION_LANGUAGE` is optional and defaults to `portuguese`.
- Dependency policy: `[tool.uv] no-build = true` prevents source builds and requires wheel availability.
- Platform constraints: Linux and macOS resolution only; Windows is excluded.
- Hardware: CUDA, Apple MPS, or CPU is selected automatically.

### 6) Evidence

- [pyproject.toml](../../pyproject.toml)
- [uv.lock](../../uv.lock)
- [.python-version](../../.python-version)
- [flake.nix](../../flake.nix)
- [Justfile](../../Justfile)
- [src/main.py](../../src/main.py)
