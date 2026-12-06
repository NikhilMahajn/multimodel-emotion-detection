"""Tests for audio decoding, preprocessing, label mapping and response building."""
import io
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

from backend.models.audio_model import (DEFAULT_AUDIO_CONFIG, SAMPLE_RATE, AudioDecodeError,
                                        BaseAudioPredictor, decode_audio, map_pretrained_labels,
                                        normalize_audio_label, preprocess_waveform)
from backend.models.text_model import EMOTIONS


def _wav_bytes(seconds: float = 0.25, sample_rate: int = SAMPLE_RATE) -> bytes:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    samples = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


def test_normalize_audio_label_aliases():
    assert normalize_audio_label("angry") == "anger"
    assert normalize_audio_label("calm") == "neutral"
    assert normalize_audio_label("neu") == "neutral"
    assert normalize_audio_label("Hap") == "joy"
    assert normalize_audio_label("fearful") == "fear"
    assert normalize_audio_label("surprised") == "surprise"
    assert normalize_audio_label("sad") == "sadness"
    assert normalize_audio_label("bogus") is None
    assert normalize_audio_label(None) is None


def test_map_pretrained_labels_collapses_ravdess_labels():
    id2label = {
        0: "angry", 1: "calm", 2: "disgust", 3: "fearful",
        4: "happy", 5: "neutral", 6: "sad", 7: "surprised",
    }
    groups, mapping, unmapped = map_pretrained_labels(id2label)
    assert unmapped == []
    assert groups[EMOTIONS.index("neutral")] == [1, 5]
    assert groups[EMOTIONS.index("joy")] == [4]
    assert groups[EMOTIONS.index("anger")] == [0]
    assert mapping[7] == "surprise"


def test_map_pretrained_labels_reports_unknown_labels():
    groups, mapping, unmapped = map_pretrained_labels({0: "angry", 1: "bored"})
    assert unmapped == ["bored"]
    assert mapping == {0: "anger"}
    assert all(not group for emotion, group in zip(EMOTIONS, groups) if emotion != "anger")


def test_preprocess_waveform_downmixes_resamples_and_truncates():
    # (channels, samples) stereo at 16 kHz; keep only 0.5 s.
    stereo = np.vstack([np.ones(16000), -np.ones(16000)]).astype(np.float32)
    processed = preprocess_waveform(stereo, sample_rate=SAMPLE_RATE, max_seconds=0.5)
    assert processed.shape == (8000,)
    assert np.allclose(processed, 0.0)

    # A different source rate is resampled to 16 kHz.
    resampled = preprocess_waveform(np.zeros(8000, dtype=np.float32),
                                    sample_rate=8000, max_seconds=10)
    assert len(resampled) == 16000


def test_preprocess_waveform_handles_nan_and_short_clips():
    wav = np.array([np.nan, 0.1, np.inf, -0.1], dtype=np.float32)
    processed = preprocess_waveform(wav, sample_rate=SAMPLE_RATE, min_seconds=0.0)
    assert np.isfinite(processed).all()
    assert processed[0] == 0.0

    with pytest.raises(ValueError):
        preprocess_waveform(np.zeros(10, dtype=np.float32), min_seconds=0.05)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_decode_audio_from_bytes_and_path(tmp_path: Path):
    data = _wav_bytes()
    from_bytes = decode_audio(data)
    assert from_bytes.dtype == np.float32
    assert abs(len(from_bytes) - int(0.25 * SAMPLE_RATE)) < 200

    path = tmp_path / "clip.wav"
    path.write_bytes(data)
    from_path = decode_audio(path)
    assert abs(len(from_path) - int(0.25 * SAMPLE_RATE)) < 200


def test_decode_audio_rejects_missing_and_empty_inputs(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        decode_audio(tmp_path / "missing.wav")
    with pytest.raises(AudioDecodeError):
        decode_audio(b"")


class FakeAudioPredictor(BaseAudioPredictor):
    cfg = {**DEFAULT_AUDIO_CONFIG, "labels": list(EMOTIONS), "top_k": 3}

    def _predict_waveforms(self, waveforms, return_embedding, calibrated):
        probs = np.tile(np.array([0.1, 0.1, 0.55, 0.1, 0.05, 0.05, 0.05]), (len(waveforms), 1))
        embeddings = np.ones((len(waveforms), 4), dtype=float) if return_embedding else None
        return probs, embeddings


def test_predict_returns_audio_metadata_and_shared_fields():
    result = FakeAudioPredictor().predict(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert result["label"] == "sadness"
    assert result["audio"]["sample_rate"] == SAMPLE_RATE
    assert result["audio"]["duration_seconds"] == 1.0
    assert result["top_k"][0]["label"] == "sadness"
    assert "embedding" not in result


def test_predict_can_return_embedding_for_fusion():
    result = FakeAudioPredictor().predict(
        np.zeros(SAMPLE_RATE, dtype=np.float32), return_embedding=True
    )
    assert result["embedding"] == [1.0, 1.0, 1.0, 1.0]
