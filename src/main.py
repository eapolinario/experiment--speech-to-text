import os
import warnings
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import torch
from dotenv import load_dotenv
from huggingface_hub import get_token
from pyannote.audio import Pipeline
from transformers import pipeline as hf_pipeline

SAMPLE_RATE = 16_000
ASR_MODEL = "openai/whisper-large-v3-turbo"


@dataclass
class DiarizationSegment:
    """A single speaker turn with start/end times."""

    speaker: str
    start: float
    end: float


class Diarizer:
    """Wrap the pyannote 4 full-waveform speaker-diarization pipeline.

    The pipeline receives the complete mono recording as an in-memory
    (waveform, sample_rate) dict and produces speaker turns for the entire
    recording. It runs on CUDA, MPS, or CPU according to the device selected
    by load_models(), and does not create a temporary WAV or stream windows.
    """

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None

    def load(self, device: str, hf_token: str | None = None) -> None:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", token=hf_token
        )
        pipeline.to(torch.device(device))
        self._pipeline = pipeline

    def diarize(self, audio: np.ndarray, sample_rate: int) -> list[DiarizationSegment]:
        if self._pipeline is None:
            raise RuntimeError("Call load() first")
        if audio is None or len(audio) == 0:
            return []

        audio = np.clip(audio, -1.0, 1.0)
        output = self._pipeline(
            {
                "waveform": torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0),
                "sample_rate": sample_rate,
            }
        )
        annotation = getattr(output, "speaker_diarization", output)

        if annotation is None:
            return []
        return [
            DiarizationSegment(speaker=speaker, start=turn.start, end=turn.end)
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]


def load_models(hf_token: str | None, language: str = "portuguese"):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Loading models on {device} (first run will download weights)...")

    asr = hf_pipeline(
        "automatic-speech-recognition",
        model=ASR_MODEL,
        device=device,
        token=hf_token,
        generate_kwargs={"language": language, "task": "transcribe"},
    )
    diarizer = Diarizer()
    diarizer.load(device, hf_token)
    return asr, diarizer


def record_until_enter() -> np.ndarray:
    frames = []
    try:
        device_rate = int(sd.query_devices(kind="input")["default_samplerate"])
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("Unable to determine the input device sample rate.")
    if device_rate <= 0:
        raise RuntimeError("Unable to determine a valid input device sample rate.")

    def callback(indata, _frame_count, _time, _status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=device_rate, channels=1, dtype="float32", callback=callback):
        input("  [recording] Press Enter to stop...")

    if not frames:
        raise RuntimeError("No audio frames were captured. Please try recording again.")

    audio = np.concatenate(frames).flatten()
    if len(audio) == 0:
        raise RuntimeError("No audio frames were captured. Please try recording again.")

    if device_rate != SAMPLE_RATE:
        # Resample using torch to avoid depending on torchaudio as a transitive dependency.
        audio_tensor = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0).unsqueeze(0)  # shape: (1, 1, T)
        orig_len = audio_tensor.shape[-1]
        new_len = int(round(orig_len * SAMPLE_RATE / device_rate))
        if new_len <= 0:
            raise RuntimeError("The captured audio could not be resampled safely.")
        audio_resampled = torch.nn.functional.interpolate(
            audio_tensor, size=new_len, mode="linear", align_corners=False
        )
        audio = audio_resampled.squeeze(0).squeeze(0).numpy()
    return audio


def transcribe_segments(
    audio: np.ndarray, asr, diarizer: Diarizer
) -> list[tuple[str, str]]:
    if audio is None or len(audio) == 0:
        return []

    segments = diarizer.diarize(audio, SAMPLE_RATE)

    results = []
    for seg in segments:
        start = int(seg.start * SAMPLE_RATE)
        end = int(seg.end * SAMPLE_RATE)
        start = max(0, min(start, len(audio)))
        end = max(0, min(end, len(audio)))
        if start >= end:
            continue
        chunk = audio[start:end]

        if len(chunk) < SAMPLE_RATE * 0.1:
            continue

        text = asr({"raw": chunk, "sampling_rate": SAMPLE_RATE})["text"].strip()
        if text:
            results.append((seg.speaker, text))

    return results


def main():
    # Suppress noisy third-party warnings that we cannot fix upstream.
    warnings.filterwarnings("ignore", category=UserWarning, module=r"pyannote\..*")
    warnings.filterwarnings("ignore", message=r".*return_token_timestamps.*")
    warnings.filterwarnings("ignore", message=r".*forced_decoder_ids.*")
    warnings.filterwarnings("ignore", message=r".*multilingual Whisper.*")
    warnings.filterwarnings("ignore", message=r".*Mean of empty slice.*", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message=r".*invalid value encountered in divide.*", category=RuntimeWarning)

    load_dotenv(".env")
    hf_token = os.environ.get("HF_TOKEN") or get_token()
    transcription_language = (os.environ.get("TRANSCRIPTION_LANGUAGE") or "").strip() or "portuguese"

    if not hf_token:
        raise RuntimeError(
            "No Hugging Face token found. Run `just hf-login`, use `nix run .#hf-login`, "
            "or set HF_TOKEN in `.env`."
        )

    asr, diarizer = load_models(hf_token, transcription_language)
    print("Ready. Press Enter to start recording. Ctrl-C or 'quit' to exit.\n")

    while True:
        try:
            cmd = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if cmd in ("quit", "exit"):
            break

        try:
            audio = record_until_enter()
        except RuntimeError as exc:
            print(f"  {exc}")
            continue

        segments = transcribe_segments(audio, asr, diarizer)

        print()
        for speaker, text in segments:
            print(f"  {speaker}: {text}")
        print()


if __name__ == "__main__":
    main()
