# Architecture

## Core Sections (Required)

### 1) Architectural Style

- Primary style: small procedural REPL with a thin `Diarizer` wrapper.
- Why: nearly all runtime behavior is in [src/main.py](../../src/main.py); no web, worker, repository, or domain-package layers exist.
- Primary constraints: Python 3.14, local microphone access, gated Hugging Face models, full in-memory audio diarization, and 16 kHz ASR.

### 2) System Flow

```text
REPL input
  -> load Whisper and pyannote once
  -> record microphone until Enter
  -> resample to 16 kHz
  -> pass the complete waveform and sample rate in memory
  -> receive pyannote speaker-diarization annotations
  -> transcribe each 100 ms+ turn with Whisper
  -> print SPEAKER_NN: text
```

1. [src/main.py](../../src/main.py) loads `.env`, requires `HF_TOKEN`, reads `TRANSCRIPTION_LANGUAGE`, and selects CUDA/MPS/CPU.
2. `main()` waits for commands; recording uses `sounddevice` callbacks and optional PyTorch linear resampling.
3. `Diarizer.load()` calls `Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=...)` and moves the pipeline to the selected device.
4. `Diarizer.diarize()` sends `{"waveform": Tensor, "sample_rate": int}` directly to pyannote and extracts `DiarizeOutput.speaker_diarization` when present.
5. `transcribe_segments()` clips speaker boundaries, drops short or empty turns, and calls Whisper once per retained turn.

### 3) Layer/Module Responsibilities

| Module | Owns | Must not own | Evidence |
|--------|------|--------------|----------|
| `main()` / REPL | Startup validation, command loop, output, runtime error recovery | Native capture callbacks or model internals | [src/main.py](../../src/main.py) |
| `record_until_enter()` | Microphone frames and resampling | Speaker/ASR policy | [src/main.py](../../src/main.py) |
| `Diarizer` | pyannote loading, device placement, in-memory inference | Microphone capture or output formatting | [src/main.py](../../src/main.py) |
| `transcribe_segments()` | Turn slicing and Whisper calls | Recording or model download | [src/main.py](../../src/main.py) |

### 4) Reused Patterns

| Pattern | Where found | Why it exists |
|---------|-------------|---------------|
| Facade/wrapper | `Diarizer` around `Pipeline` | Keeps the rest of the app focused on a `diarize()` interface | [src/main.py](../../src/main.py) |
| Dataclass value object | `DiarizationSegment` | Carries speaker and time boundaries together | [src/main.py](../../src/main.py) |
| Fail-fast startup | Missing `HF_TOKEN` raises immediately | Prevents model setup without gated-model credentials | [src/main.py](../../src/main.py) |
| REPL recovery | Recording `RuntimeError` is caught and printed | Keeps the process usable after an empty or unavailable recording | [src/main.py](../../src/main.py) |

### 5) Known Architectural Risks

- Full recordings remain in memory for pyannote and NumPy resampling, so long sessions increase RAM use.
- Whisper inference is sequential per speaker turn, so latency grows with turn count.
- The application is coupled to one source module and to the pyannote 3.1 pipeline checkpoint API exposed by pyannote-audio 4.

### 6) Evidence

- [src/main.py](../../src/main.py)
- [README.md](../../README.md)
- [pyproject.toml](../../pyproject.toml)
