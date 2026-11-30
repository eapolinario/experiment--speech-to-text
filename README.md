# Speech-to-text and speaker diarization experiment

A Python REPL that records microphone input, identifies speakers via diarization, and transcribes each speaker's speech.

## How it works

1. Records audio until you press Enter
2. Runs speaker diarization to split audio by speaker
3. Transcribes each segment with [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
4. Prints labeled output: `SPEAKER_00: ...`, `SPEAKER_01: ...`

Both models automatically use the best available hardware:

| Backend | Hardware | Notes |
|---|---|---|
| [CUDA](https://developer.nvidia.com/cuda-toolkit) | NVIDIA GPUs | Preferred when available |
| [MPS](https://developer.apple.com/metal/) | Apple Silicon (M1/M2/M3/M4) | Metal Performance Shaders via macOS |
| CPU | Any | Fallback when no GPU is detected |

Device selection is automatic — no configuration needed.

## Diarization

Speaker diarization loads [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) through pyannote-audio 4.

## Setup

### Prerequisites

- [Nix](https://nixos.org/) with flakes enabled
- [direnv](https://direnv.net/) (recommended, for automatic shell activation)
- A [HuggingFace token](https://huggingface.co/settings/tokens) with gated access to:
  - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)

Authenticate with Hugging Face once. This stores the token in the Hugging Face CLI cache; the app uses that cached token automatically:

```bash
just hf-login
# or: nix run .#hf-login
```

Check which account is logged in:

```bash
just hf-status
# or: nix run .#hf-status
```

You can also copy the environment template and set `HF_TOKEN` explicitly:

```bash
cp .env.example .env
```

The template also sets `TRANSCRIPTION_LANGUAGE=portuguese`, matching the application's Portuguese transcription setup. An explicit `HF_TOKEN` in `.env` takes precedence over the cached Hugging Face login.

### Install

The Nix flake provides `uv`, `just`, and PortAudio. Inside the flake, `uv` manages the CPython 3.14 environment; it does not use a system or Nix-provided Python 3.14 package.

With direnv (recommended — shell activates automatically on `cd`):

```bash
direnv allow
just sync
```

Without direnv:

```bash
nix develop
just sync
```

### Run

```bash
just run
```

## Commands

| Command | Description |
|---|---|
| `just run` | Start the REPL |
| `just test` | Run tests |
| `just test-cov` | Run tests with coverage |
| `just sync` | Install/update dependencies |
| `just hf-login` | Authenticate with Hugging Face through the CLI |
| `just hf-status` | Show the currently logged-in Hugging Face account |
