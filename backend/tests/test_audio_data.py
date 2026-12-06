"""Tests for manifest loading, waveform caching and audio batching."""
import io
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.models.audio_model import SAMPLE_RATE
from backend.models.text_model import EMOTIONS
from backend.services.audio_data import (AudioEmotionDataset, augment_waveform,
                                         load_audio_manifest, make_audio_collate)


def _write_wav(path: Path, seconds: float = 0.25, sample_rate: int = SAMPLE_RATE):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    samples = (0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())


def test_load_audio_manifest_maps_labels_and_relative_paths(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    _write_wav(audio_dir / "a.wav")
    _write_wav(audio_dir / "b.wav")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,emotion,text\n"
        "a.wav,Happy,I am glad\n"
        "b.wav,calm,Feeling okay\n"
        "missing.wav,sad,No file\n"
    )

    samples = load_audio_manifest(
        manifest, audio_col="path", label_col="emotion", audio_root=str(audio_dir)
    )
    assert len(samples) == 2
    assert samples[0]["label"] == EMOTIONS.index("joy")
    assert samples[1]["label"] == EMOTIONS.index("neutral")
    assert samples[0]["text"] == "I am glad"
    assert Path(samples[0]["audio"]).is_absolute()


def test_load_audio_manifest_uses_csv_directory_by_default(tmp_path: Path):
    _write_wav(tmp_path / "clip.wav")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio,label\nclip.wav,sadness\n")
    samples = load_audio_manifest(manifest)
    assert len(samples) == 1
    assert samples[0]["label"] == EMOTIONS.index("sadness")
    assert Path(samples[0]["audio"]) == tmp_path / "clip.wav"


def test_load_audio_manifest_rejects_unknown_columns(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio,label\nclip.wav,sadness\n")
    with pytest.raises(ValueError):
        load_audio_manifest(manifest, audio_col="missing")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_audio_dataset_caches_decoded_waveforms(tmp_path: Path):
    audio_path = tmp_path / "clip.wav"
    _write_wav(audio_path, seconds=0.5)
    dataset = AudioEmotionDataset(
        [{"audio": str(audio_path), "label": EMOTIONS.index("joy")}],
        max_seconds=10.0,
        cache_dir=str(tmp_path / "cache"),
    )
    first = dataset[0]
    second = dataset[0]
    assert first["label"] == EMOTIONS.index("joy")
    assert first["waveform"].shape == second["waveform"].shape
    assert len(first["waveform"]) == int(0.5 * SAMPLE_RATE)
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 1


def test_make_audio_collate_pads_and_adds_labels():
    class FakeFeatureExtractor:
        def __call__(self, waveforms, sampling_rate, padding, return_tensors,
                     return_attention_mask):
            width = max(len(w) for w in waveforms)
            values = torch.zeros((len(waveforms), width))
            mask = torch.zeros((len(waveforms), width), dtype=torch.long)
            for i, wav in enumerate(waveforms):
                values[i, :len(wav)] = torch.as_tensor(wav)
                mask[i, :len(wav)] = 1
            return {"input_values": values, "attention_mask": mask}

    collate = make_audio_collate(FakeFeatureExtractor())
    batch = collate([
        {"waveform": np.zeros(10, dtype=np.float32), "label": 0},
        {"waveform": np.zeros(20, dtype=np.float32), "label": 3},
    ])
    assert batch["input_values"].shape == (2, 20)
    assert batch["attention_mask"].sum().item() == 30
    assert batch["labels"].tolist() == [0, 3]


def test_augment_waveform_keeps_shape_and_range():
    wav = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    augmented = augment_waveform(wav, rng=np.random.default_rng(0))
    assert augmented.shape == wav.shape
    assert augmented.dtype == np.float32
    assert float(augmented.min()) >= -1.0
    assert float(augmented.max()) <= 1.0
