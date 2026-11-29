# External Integrations

## Core Sections (Required)

### 1) Integration Inventory

| System | Type | Purpose | Auth model | Criticality | Evidence |
|--------|------|---------|------------|-------------|----------|
| Hugging Face Hub | Model/API download | Supplies Whisper and pyannote model weights | `HF_TOKEN` environment variable; gated-model access | High | [src/main.py](../../src/main.py), [README.md](../../README.md) |
| OpenAI Whisper | ML model (`openai/whisper-large-v3-turbo`) | Automatic speech recognition, fixed Portuguese task/transcription language | Hugging Face model access | High | [src/main.py](../../src/main.py) |
| pyannote/diart | Local model pipeline | Speaker segmentation and embedding/turn diarization | Hugging Face token passed to model loaders | High | [src/main.py](../../src/main.py), [pyproject.toml](../../pyproject.toml) |
| Local microphone / PortAudio | Device I/O | Captures raw live audio | OS/device permissions | High | [src/main.py](../../src/main.py), [flake.nix](../../flake.nix) |

The README names `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`; the runtime code configures diart with `pyannote/segmentation` and `pyannote/embedding`, so model repository names differ in documentation versus runtime. This is a documentation/integration detail to verify rather than evidence of a second pipeline.

### 2) Data Stores

| Store | Role | Access layer | Key risk | Evidence |
|-------|------|--------------|----------|----------|
| No persistent database | `[TODO]` — none is present | none | Transcript and recording state are process-local only | [src/main.py](../../src/main.py) |
| Temporary WAV file | Bridges NumPy audio to `FileAudioSource` | `Diarizer.diarize()` | Disk I/O failure or cleanup failure | [src/main.py](../../src/main.py) |

### 3) Secrets and Credentials Handling

- Credential sources: `python-dotenv` loads `.env`; code reads `HF_TOKEN` from `os.environ`.
- Hardcoding checks: no Hugging Face token value is present in source; `.env` is excluded in [.gitignore](../../.gitignore).
- Environment template: no `.env.example` or `.env.template` is committed.
- Lifecycle/rotation: `[TODO]` — no rotation or revocation process is documented.

### 4) Reliability and Failure Behavior

- Retry/backoff: none implemented around Hugging Face downloads or model inference.
- Timeout policy: none configured for microphone, model download, or inference.
- Circuit breaker/fallback: none. Model loading and ASR/diarization errors are allowed to propagate or stop startup/record processing.
- Partial fallback: hardware selection falls back to CPU if CUDA and MPS are unavailable.
- Temporary audio cleanup: `Diarizer.diarize()` removes the temporary WAV in a `finally`-style block even when inference raises.

### 5) Observability for Integrations

- Logging around external calls: no structured logging or integration metrics; model loading prints only the selected device.
- Metrics/tracing: none configured.
- User status: the REPL prints recording, loading, and transcript status.
- Missing visibility gaps: no download timing, inference latency, speaker-turn telemetry, microphone errors, or Hugging Face failure diagnostics beyond exceptions.

### 6) Evidence

- [src/main.py](../../src/main.py)
- [README.md](../../README.md)
- [.gitignore](../../.gitignore)
- [flake.nix](../../flake.nix)
