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

Speaker diarization loads [pyannote/segmentation](https://huggingface.co/pyannote/segmentation) and [pyannote/embedding](https://huggingface.co/pyannote/embedding).

## Setup

### Prerequisites

- [Nix](https://nixos.org/) with flakes enabled
- [direnv](https://direnv.net/) (recommended, for automatic shell activation)
- A [HuggingFace token](https://huggingface.co/settings/tokens) with gated access to:
  - [pyannote/segmentation](https://huggingface.co/pyannote/segmentation)
  - [pyannote/embedding](https://huggingface.co/pyannote/embedding)

Copy the environment template and add your token:

```bash
cp .env.example .env
```

Set `HF_TOKEN` in `.env`. The template also sets `TRANSCRIPTION_LANGUAGE=portuguese`, matching the application's Portuguese transcription setup.

> **Note:** Setting `HF_TOKEN` in a `.env` file authenticates your requests to the HuggingFace Hub and alleviates rate-limit issues.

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
