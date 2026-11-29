import os
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src import main as main_module
from src.main import (
    Diarizer,
    load_models,
    record_until_enter,
    transcribe_segments,
)


def test_transcribe_segments_filters_short_chunks():
    diarizer = MagicMock()
    diarizer.diarize.return_value = [
        MagicMock(speaker="SPEAKER_00", start=0.0, end=0.05),  # too short — filtered
        MagicMock(speaker="SPEAKER_01", start=1.0, end=2.0),
    ]

    asr = MagicMock(return_value={"text": "hello"})
    audio = np.zeros(32_000, dtype=np.float32)

    results = transcribe_segments(audio, asr, diarizer)

    assert results == [("SPEAKER_01", "hello")]
    assert asr.call_count == 1


def test_transcribe_segments_skips_empty_text():
    diarizer = MagicMock()
    diarizer.diarize.return_value = [
        MagicMock(speaker="SPEAKER_00", start=0.0, end=1.0),
    ]

    asr = MagicMock(return_value={"text": "  "})
    audio = np.zeros(32_000, dtype=np.float32)

    results = transcribe_segments(audio, asr, diarizer)

    assert results == []


def test_diarize_writes_wav_with_correct_params():
    """diarize() writes a mono 16-bit WAV at the given sample rate, then deletes it."""
    diarizer = Diarizer()
    diarizer._pipeline = MagicMock()

    annotation = MagicMock()
    annotation.itertracks.return_value = []

    captured = {}

    def fake_source(path, sample_rate):
        with wave.open(path, "rb") as wf:
            captured["channels"] = wf.getnchannels()
            captured["sampwidth"] = wf.getsampwidth()
            captured["framerate"] = wf.getframerate()
            captured["nframes"] = wf.getnframes()
        captured["path"] = path
        return MagicMock()

    with patch("src.main.FileAudioSource", side_effect=fake_source), \
         patch("src.main.StreamingInference") as mock_inf_cls:
        mock_inf_cls.return_value.return_value = annotation
        audio = np.zeros(3_200, dtype=np.float32)  # 0.2 s at 16 kHz
        result = diarizer.diarize(audio, 16_000)

    assert result == []
    assert captured["channels"] == 1
    assert captured["sampwidth"] == 2   # 16-bit
    assert captured["framerate"] == 16_000
    assert captured["nframes"] == 3_200
    # Temp file must be deleted after diarize() returns
    assert not os.path.exists(captured["path"])


def test_diarize_writes_wav_in_multiple_chunks():
    """diarize() writes all samples even when audio exceeds _WAV_CHUNK size."""
    diarizer = Diarizer()
    diarizer._pipeline = MagicMock()

    annotation = MagicMock()
    annotation.itertracks.return_value = []

    captured = {}

    def fake_source(path, sample_rate):
        with wave.open(path, "rb") as wf:
            captured["nframes"] = wf.getnframes()
        return MagicMock()

    # Use audio longer than _WAV_CHUNK (16_000) to exercise multi-chunk path
    n_samples = Diarizer._WAV_CHUNK * 3 + 500
    with patch("src.main.FileAudioSource", side_effect=fake_source), \
         patch("src.main.StreamingInference") as mock_inf_cls:
        mock_inf_cls.return_value.return_value = annotation
        audio = np.zeros(n_samples, dtype=np.float32)
        diarizer.diarize(audio, 16_000)

    assert captured["nframes"] == n_samples


def test_diarize_cleans_up_on_inference_error():
    """Temp WAV file is deleted even when inference() raises."""
    diarizer = Diarizer()
    diarizer._pipeline = MagicMock()

    captured_path = []

    def fake_source(path, sample_rate):
        captured_path.append(path)
        return MagicMock()

    with patch("src.main.FileAudioSource", side_effect=fake_source), \
         patch("src.main.StreamingInference") as mock_inf_cls:
        mock_inf_cls.return_value.side_effect = RuntimeError("inference failed")
        audio = np.zeros(3_200, dtype=np.float32)
        with pytest.raises(RuntimeError, match="inference failed"):
            diarizer.diarize(audio, 16_000)

    assert len(captured_path) == 1
    assert not os.path.exists(captured_path[0])


def test_record_until_enter_raises_when_no_frames_are_captured():
    with patch("src.main.sd.query_devices", return_value={"default_samplerate": 16000}), \
         patch("src.main.sd.InputStream") as mock_input_stream, \
         patch("builtins.input", return_value=""):
        with pytest.raises(RuntimeError, match="No audio frames were captured"):
            record_until_enter()

    mock_input_stream.assert_called_once()


def test_record_until_enter_resamples_mocked_device_rate():
    def fake_input_stream(*_args, **kwargs):
        callback = kwargs["callback"]
        callback(np.ones((4, 1), dtype=np.float32), 4, None, None)
        return MagicMock()

    with patch("src.main.sd.query_devices", return_value={"default_samplerate": 8000}), \
         patch("src.main.sd.InputStream", side_effect=fake_input_stream) as mock_input_stream, \
         patch("builtins.input", return_value=""):
        audio = record_until_enter()

    mock_input_stream.assert_called_once()
    assert audio.shape == (8,)
    assert audio.dtype == np.float32
    np.testing.assert_allclose(audio, np.ones(8, dtype=np.float32))


def test_transcribe_segments_handles_empty_audio():
    diarizer = MagicMock()
    asr = MagicMock()

    results = transcribe_segments(np.array([], dtype=np.float32), asr, diarizer)

    assert results == []
    diarizer.diarize.assert_not_called()
    asr.assert_not_called()


def test_transcribe_segments_clips_out_of_range_segment_boundaries():
    diarizer = MagicMock()
    diarizer.diarize.return_value = [
        MagicMock(speaker="SPEAKER_00", start=-2.0, end=10.0),
    ]
    asr = MagicMock(return_value={"text": "clipped"})
    audio = np.zeros(32_000, dtype=np.float32)

    results = transcribe_segments(audio, asr, diarizer)

    assert results == [("SPEAKER_00", "clipped")]
    asr_args = asr.call_args.args[0]
    assert asr_args["sampling_rate"] == 16_000
    assert asr_args["raw"].shape == (32_000,)


@pytest.mark.parametrize(
    ("cuda_available", "mps_available", "expected_device"),
    [
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_load_models_device_priority(cuda_available, mps_available, expected_device):
    with patch("src.main.torch.cuda.is_available", return_value=cuda_available), \
         patch("src.main.torch.backends.mps.is_available", return_value=mps_available), \
         patch("src.main.hf_pipeline", return_value=MagicMock()) as mock_pipeline, \
         patch("src.main.Diarizer") as mock_diarizer_cls:
        asr, diarizer = load_models("hf-token", "english")

    mock_pipeline.assert_called_once()
    assert mock_pipeline.call_args.kwargs["token"] == "hf-token"
    assert mock_pipeline.call_args.kwargs["device"] == expected_device
    assert mock_pipeline.call_args.kwargs["generate_kwargs"] == {
        "language": "english",
        "task": "transcribe",
    }
    mock_diarizer_cls.return_value.load.assert_called_once_with(expected_device, "hf-token")
    assert asr is mock_pipeline.return_value
    assert diarizer is mock_diarizer_cls.return_value


@pytest.mark.parametrize(
    ("transcription_language", "expected_language"),
    [(None, "portuguese"), ("   ", "portuguese"), ("english", "english")],
)
def test_main_passes_transcription_language_to_load_models(
    monkeypatch, transcription_language, expected_language
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("TRANSCRIPTION_LANGUAGE", raising=False)
    if transcription_language is not None:
        monkeypatch.setenv("TRANSCRIPTION_LANGUAGE", transcription_language)
    monkeypatch.setenv("HF_TOKEN", "hf-token")

    with patch("src.main.warnings.filterwarnings"), \
         patch("src.main.load_dotenv"), \
         patch("src.main.load_models", return_value=(MagicMock(), MagicMock())) as mock_load_models, \
         patch("builtins.input", return_value="quit"):
        main_module.main()

    mock_load_models.assert_called_once_with("hf-token", expected_language)


def test_main_recovers_after_recording_error(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf-token")

    with patch("src.main.warnings.filterwarnings"), \
         patch("src.main.load_dotenv"), \
         patch("src.main.load_models", return_value=(MagicMock(), MagicMock())), \
         patch("src.main.record_until_enter", side_effect=RuntimeError("No audio frames were captured")), \
         patch("builtins.input", side_effect=["", "quit"]):
        main_module.main()

    assert "No audio frames were captured" in capsys.readouterr().out


def test_main_missing_hf_token_starts_with_clear_error(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with patch("src.main.warnings.filterwarnings"), \
         patch("src.main.load_dotenv"), \
         patch("src.main.load_models") as mock_load_models:
        with pytest.raises(RuntimeError, match="HF_TOKEN not set"):
            main_module.main()

    mock_load_models.assert_not_called()
