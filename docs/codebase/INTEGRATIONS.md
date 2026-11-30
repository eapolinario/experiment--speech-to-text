# External Integrations

## Core Sections (Required)

### 1) Integration Inventory

| System | Type | Purpose | Auth model | Criticality | Evidence |
|--------|------|---------|------------|-------------|----------|
| Hugging Face Hub | Model/API download | Supplies Whisper and pyannote weights | `HF_TOKEN`; gated-model access | High | [src/main.py](../../src/main.py), [README.md](../../README.md) |
| OpenAI Whisper | Hugging Face ASR model | Transcribes diarized speaker turns | Hugging Face model access | High | [src/main.py](../../src/main.py) |
| pyannote-audio 4 | Local speaker-diarization pipeline | Identifies timed speaker turns | `HF_TOKEN` passed to `Pipeline.from_pretrained` | High | [src/main.py](../../src/main.py), [pyproject.toml](../../pyproject.toml) |
| Local microphone / PortAudio | Device I/O | Captures live float32 audio | OS/device permissions | High | [src/main.py](../../src/main.py), [flake.nix](../../flake.nix) |

### 2) Data Stores

| Store | Role | Access layer | Key risk | Evidence |
|-------|------|--------------|----------|----------|
| None/persistent database | `[TODO]` — no persistent database is present | none | Recording and transcript state is process-local | [src/main.py](../../src/main.py) |
| In-memory waveform | Holds full recording for resampling and pyannote | `record_until_enter()` / `Diarizer.diarize()` | Long recordings increase RAM use | [src/main.py](../../src/main.py) |

### 3) Secrets and Credentials Handling

- Credential source: [.env.example](../../.env.example) documents optional `HF_TOKEN`; [.env](../../.env) is ignored and loaded explicitly by `load_dotenv(".env")`. If no environment token exists, [src/main.py](../../src/main.py) falls back to the Hugging Face CLI cache returned by `huggingface_hub.get_token()`.
- Hardcoding: no token value is stored in source. [.gitignore](../../.gitignore) excludes `.env`.
- Optional config: `TRANSCRIPTION_LANGUAGE` defaults to `portuguese` and accepts a non-empty override.
- Authentication commands: `just hf-login` runs `hf auth login`; `just hf-status` runs `hf auth whoami`; matching Nix apps are available through `nix run .#hf-login` and `nix run .#hf-status`.
- Lifecycle/rotation: `[TODO]` — no documented rotation or revocation process exists.

### 4) Reliability and Failure Behavior

- Retry/backoff: none implemented around Hugging Face downloads or model inference.
- Timeout policy: none configured for model downloads or inference.
- Hardware fallback: CUDA, then MPS, then CPU.
- Recording fallback: recording `RuntimeError` is printed and the REPL continues.
- External model failures: exceptions propagate to the caller/terminal.

### 5) Observability for Integrations

- Logging: only the selected device and user-facing status/transcript are printed.
- Metrics/tracing: none configured.
- Gaps: no model download timing, inference latency, speaker-turn telemetry, or structured microphone/model error reporting.

### 6) Evidence

- [src/main.py](../../src/main.py)
- [README.md](../../README.md)
- [.env.example](../../.env.example)
- [.gitignore](../../.gitignore)
- [flake.nix](../../flake.nix)
