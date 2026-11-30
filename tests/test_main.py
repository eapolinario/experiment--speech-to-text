from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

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


def test_diarizer_load():
    with patch("src.main.Pipeline") as mock_pipeline:
        pipeline = mock_pipeline.from_pretrained.return_value
        diarizer = Diarizer()
        diarizer.load("cpu", "hf-token")

    mock_pipeline.from_pretrained.assert_called_once_with(
        "pyannote/speaker-diarization-3.1", token="hf-token"
    )
    pipeline.to.assert_called_once_with(torch.device("cpu"))
    assert diarizer._pipeline is pipeline


def test_diarizer_diarize_uses_in_memory_pipeline():
    diarizer = Diarizer()
    pipeline = MagicMock()
    diarizer._pipeline = pipeline

    speaker_diarization = MagicMock()
    speaker_diarization.itertracks.return_value = [
        (SimpleNamespace(start=0.25, end=1.25), 0, "SPEAKER_00"),
        (SimpleNamespace(start=2.0, end=3.5), 1, "SPEAKER_01"),
    ]
    pipeline.return_value = SimpleNamespace(speaker_diarization=speaker_diarization)

    audio = np.arange(32_000, dtype=np.float32) / 32_000
    result = diarizer.diarize(audio, 16_000)

    pipeline.assert_called_once()
    pipeline_input = pipeline.call_args.args[0]
    assert set(pipeline_input) == {"waveform", "sample_rate"}
    assert pipeline_input["sample_rate"] == 16_000
    assert torch.equal(
        pipeline_input["waveform"], torch.from_numpy(audio).unsqueeze(0)
    )

    assert len(result) == 2
    assert result[0].speaker == "SPEAKER_00"
    assert result[0].start == 0.25
    assert result[0].end == 1.25
    assert result[1].speaker == "SPEAKER_01"
    assert result[1].start == 2.0
    assert result[1].end == 3.5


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
         patch("src.main.load_dotenv") as mock_load_dotenv, \
         patch("src.main.load_models", return_value=(MagicMock(), MagicMock())) as mock_load_models, \
         patch("builtins.input", return_value="quit"):
        main_module.main()

    mock_load_dotenv.assert_called_once_with(".env")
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


def test_main_uses_cached_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with patch("src.main.warnings.filterwarnings"), \
         patch("src.main.load_dotenv"), \
         patch("src.main.get_token", return_value="hf-cached-token") as mock_get_token, \
         patch("src.main.load_models", return_value=(MagicMock(), MagicMock())) as mock_load_models, \
         patch("builtins.input", return_value="quit"):
        main_module.main()

    mock_get_token.assert_called_once_with()
    mock_load_models.assert_called_once_with("hf-cached-token", "portuguese")


def test_main_missing_hf_token_starts_with_clear_error(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with patch("src.main.warnings.filterwarnings"), \
         patch("src.main.load_dotenv"), \
         patch("src.main.get_token", return_value=None), \
         patch("src.main.load_models") as mock_load_models:
        with pytest.raises(RuntimeError, match="No Hugging Face token found"):
            main_module.main()

    mock_load_models.assert_not_called()
