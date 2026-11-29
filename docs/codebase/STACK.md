# Technology Stack

## Core Sections (Required)

### 1) Runtime Summary

| Area | Value | Evidence |
|------|-------|----------|
| Primary language | Python | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| Runtime + version | CPython 3.12; `>=3.12,<3.13` | [pyproject.toml](../../pyproject.toml) |
| Package manager | `uv` | [pyproject.toml](../../pyproject.toml), [Justfile](../../Justfile), [uv.lock](../../uv.lock) |
| Module/build system | Plain Python script; no package build or packaging module declared | [Justfile](../../Justfile), [src/main.py](../../src/main.py) |
| Development shell | Nix flakes with direnv | [flake.nix](../../flake.nix), [.envrc](../../.envrc) |

### 2) Production Frameworks and Dependencies

| Dependency | Constraint | Role in system | Evidence |
|------------|------------|----------------|----------|
| `transformers` | `>=4.40` | Provides the Hugging Face automatic-speech-recognition pipeline | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `torch` | `>=2.0,<2.6` | Device detection, tensor resampling, model execution | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `torchaudio` | `>=2.0,<2.6` | Declared audio dependency; not imported directly by project source | [pyproject.toml](../../pyproject.toml) |
| `sounddevice` | `>=0.4` | Reads live microphone input through PortAudio | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `diart` | `>=0.9` | Streaming diarization wrapper and audio source/inference classes | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `huggingface-hub` | `>=0.20` | Authenticated access to gated Hugging Face models | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |
| `python-dotenv` | `>=1.0` | Loads `HF_TOKEN` from `.env` | [pyproject.toml](../../pyproject.toml), [src/main.py](../../src/main.py) |

NumPy is imported directly in [src/main.py](../../src/main.py) but is not declared directly in [pyproject.toml](../../pyproject.toml); it is currently provided transitively.

### 3) Development Toolchain

| Tool | Purpose | Evidence |
|------|---------|----------|
| `pytest` | Unit test runner | [pyproject.toml](../../pyproject.toml), [Justfile](../../Justfile) |
| `pytest-cov` | Coverage reporting | [pyproject.toml](../../pyproject.toml), [Justfile](../../Justfile) |
| `Nix` / `flake-utils` | Reproducible development shell | [flake.nix](../../flake.nix), [flake.lock](../../flake.lock) |
| `Just` | Task runner for run, test, coverage, and dependency sync | [Justfile](../../Justfile) |
| PortAudio | Native audio library loaded by `sounddevice` | [flake.nix](../../flake.nix) |

No linter or formatter configuration is present.

### 4) Key Commands

```bash
# Install/update dependencies
just sync

# Run the REPL
just run

# Run tests
just test

# Run coverage
just test-cov
```

### 5) Environment and Config

- Config sources: [`.envrc`](../../.envrc) activates the Nix flake; [`.env`](../../.env) is loaded by `python-dotenv`; [pyproject.toml](../../pyproject.toml) controls Python and uv dependency constraints.
- Required env vars: `HF_TOKEN` (confirmed in [src/main.py](../../src/main.py)); no `.env.example` or template is committed.
- Platform constraints: uv explicitly resolves only Linux and macOS in [pyproject.toml](../../pyproject.toml). The Nix shell supplies PortAudio and sets `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH` in [flake.nix](../../flake.nix).
- Hardware: CUDA, Apple MPS, or CPU is selected automatically in [src/main.py](../../src/main.py).

### 6) Evidence

- [pyproject.toml](../../pyproject.toml)
- [uv.lock](../../uv.lock)
- [flake.nix](../../flake.nix)
- [Justfile](../../Justfile)
- [src/main.py](../../src/main.py)
