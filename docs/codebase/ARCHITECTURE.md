# Architecture

## Core Sections (Required)

### 1) Architectural Style

- Primary style: small, procedural REPL application with a thin `Diarizer` wrapper.
- Why this classification: nearly all runtime behavior is implemented in [src/main.py](../../src/main.py); there are no controllers, services, repositories, web routes, workers, or separate domain packages.
- Primary constraints: local microphone access, gated Hugging Face models, 16 kHz transcription audio, and hardware-dependent CUDA/MPS/CPU execution.

### 2) System Flow

```text
REPL input
  -> load HF models once
  -> record microphone until Enter
  -> resample to 16 kHz
  -> write temporary 16-bit mono WAV
  -> stream the WAV through diart/pyannote
  -> receive timed speaker turns
  -> transcribe each turn with Whisper
  -> print SPEAKER_NN: text
```

1. [src/main.py](../../src/main.py) loads `.env`, requires `HF_TOKEN`, selects a device, and initializes Whisper and the diarizer.
2. `main()` waits for a REPL command; a non-quit command starts `record_until_enter()`.
3. The microphone callback collects float32 frames, and the function resamples them to 16 kHz with PyTorch interpolation when needed.
4. `Diarizer.diarize()` writes a temporary mono 16-bit PCM WAV in bounded chunks, runs `StreamingInference`, converts annotation tracks into `DiarizationSegment` objects, and removes the temporary file.
5. `transcribe_segments()` slices each speaker turn, drops chunks shorter than 100 ms or with empty ASR text, and returns `(speaker, text)` pairs.

### 3) Layer/Module Responsibilities

| Layer or module | Owns | Must not own | Evidence |
|-----------------|------|--------------|----------|
| `main()` / REPL loop | Startup validation, command loop, model orchestration, final output | Native capture callbacks or model internals | [src/main.py](../../src/main.py) |
| `record_until_enter()` | `sounddevice` input stream, frame collection, resampling | Speaker segmentation or transcription | [src/main.py](../../src/main.py) |
| `Diarizer` | pyannote/diart configuration, WAV preparation, streaming inference | Microphone access or ASR prompt handling | [src/main.py](../../src/main.py) |
| `transcribe_segments()` | Turn slicing, short-turn filtering, Whisper calls | Recording or model download | [src/main.py](../../src/main.py) |

### 4) Reused Patterns

| Pattern | Where found | Why it exists |
|---------|-------------|---------------|
| Facade/wrapper | `Diarizer` around diart models and streaming inference | Gives recording-level code a small `load`/`diarize` interface | [src/main.py](../../src/main.py) |
| Dataclass value object | `DiarizationSegment` | Carries speaker and time boundaries together | [src/main.py](../../src/main.py) |
| Fail-fast startup | Missing `HF_TOKEN` raises immediately in `main()` | Prevents model loading without required gated-model credentials | [src/main.py](../../src/main.py) |
| Temporary-resource cleanup | `NamedTemporaryFile` plus `finally` cleanup in `Diarizer.diarize()` | Ensures the WAV is removed after success or inference error | [src/main.py](../../src/main.py) |

### 5) Known Architectural Risks

- One source module mixes CLI orchestration, hardware selection, audio I/O, integration setup, and transcription policy, so changes can have broad local impact.
- Recording length is held in memory and model operations are sequential: recording to diarization to one Whisper call per turn.
- External model availability, Hugging Face access, and native PortAudio availability are startup/runtime dependencies with no persistence or service abstraction.

### 6) Evidence

- [src/main.py](../../src/main.py)
- [README.md](../../README.md)
- [pyproject.toml](../../pyproject.toml)
