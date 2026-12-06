"""Generic voice-emotion dataset loading, waveform datasets and batching.

The voice pipeline accepts either MELD clips (``datasets/MELD.Raw``) or a manifest CSV, so the same
trainer can be adapted to in-domain counselling/support audio.  Audio is decoded with ffmpeg at
16 kHz and cached as ``float16`` ``.npy`` files when ``cache_dir`` is provided; decoding thousands of
``.mp4`` files on every epoch would otherwise dominate training time.

Expected manifest columns (names are configurable):

* ``audio``: path to an audio/video file (absolute, or relative to the CSV / ``audio_root``);
* ``label``: emotion label, normalised through the shared label aliases;
* optionally ``text`` and ``context`` for later multimodal fusion experiments.

Rows with an unknown label or a missing audio file are skipped with a warning.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from backend.models.audio_model import (SAMPLE_RATE, decode_audio, normalize_audio_label,
                                        preprocess_waveform)
from backend.models.text_model import EMOTIONS
from backend.services.text_data import read_csv

logger = logging.getLogger(__name__)

EMO2ID = {emotion: index for index, emotion in enumerate(EMOTIONS)}


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean_text(value) -> str:
    return " ".join(str(value).replace("\x92", "'").replace("\x91", "'")
                    .replace("\x93", '"').replace("\x94", '"').split())


def _parse_context(value) -> list[str]:
    if _is_missing(value):
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except json.JSONDecodeError:
            pass
    for separator in ("||", "|"):
        if separator in text:
            return [part.strip() for part in text.split(separator) if part.strip()]
    return [text]


def _map_label(raw, label_map: Optional[Mapping[str, str]]) -> Optional[str]:
    if label_map:
        key = str(raw).strip().lower()
        if key in label_map:
            raw = label_map[key]
    return normalize_audio_label(raw)


def load_audio_manifest(
    path,
    *,
    audio_col: str = "audio",
    label_col: str = "label",
    text_col: Optional[str] = None,
    context_col: Optional[str] = None,
    audio_root: Optional[str] = None,
    label_map: Optional[Mapping[str, str]] = None,
    encoding: Optional[str] = None,
) -> list[dict]:
    """Load a CSV manifest and return ``{"audio", "label", ...}`` samples."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio manifest not found: {path}")
    df = read_csv(path, encoding=encoding)

    if text_col is None and "text" in df.columns:
        text_col = "text"
    missing = [col for col in (audio_col, label_col) if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}; found {list(df.columns)}")
    for col in (text_col, context_col):
        if col and col not in df.columns:
            raise ValueError(f"{path} has no column {col!r}; found {list(df.columns)}")

    base = Path(audio_root) if audio_root else path.parent
    samples: list[dict] = []
    skipped: Counter[str] = Counter()

    for _, row in df.iterrows():
        raw_audio = row[audio_col]
        if _is_missing(raw_audio) or not str(raw_audio).strip():
            skipped["empty_audio"] += 1
            continue
        audio_path = Path(str(raw_audio).strip())
        if not audio_path.is_absolute():
            audio_path = base / audio_path
        if not audio_path.exists():
            skipped["missing_audio"] += 1
            continue

        label = _map_label(row[label_col], label_map)
        if label is None:
            skipped[str(row[label_col]).strip().lower()] += 1
            continue

        sample = {
            "audio": str(audio_path),
            "label": EMO2ID[label],
            "raw_label": str(row[label_col]).strip(),
        }
        if text_col and text_col in df.columns:
            text = row[text_col]
            if not _is_missing(text):
                sample["text"] = _clean_text(text)
        if context_col and context_col in df.columns:
            sample["context"] = _parse_context(row[context_col])
        samples.append(sample)

    if skipped:
        logger.warning(
            "Skipped %d row(s) while loading %s: %s",
            sum(skipped.values()), path, dict(skipped.most_common(10)),
        )
    if not samples:
        raise ValueError(f"No usable audio samples in {path} (audio column={audio_col!r})")
    return samples


def augment_waveform(waveform: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Light, label-preserving augmentation: random gain plus optional low-level noise."""
    rng = rng or np.random.default_rng()
    wav = np.asarray(waveform, dtype=np.float32)
    gain = float(10.0 ** (rng.uniform(-6.0, 6.0) / 20.0))
    wav = wav * gain
    if rng.random() < 0.35:
        noise = rng.standard_normal(len(wav)).astype(np.float32)
        wav = wav + noise * float(rng.uniform(0.001, 0.006))
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def _cache_path(cache_dir: Path, audio_path: Path, max_seconds: float) -> Path:
    key = f"{audio_path.resolve()}|{float(max_seconds):.3f}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{audio_path.stem}-{digest}.npy"


class AudioEmotionDataset(Dataset):
    """Returns ``{"waveform": float32 array, "label": int}`` for each sample.

    ``cache_dir`` is strongly recommended for MELD: the first epoch decodes each clip with ffmpeg,
    later epochs load a small ``.npy`` file instead.
    """

    def __init__(self, samples: Sequence[dict], sample_rate: int = SAMPLE_RATE,
                 max_seconds: float = 10.0, cache_dir: Optional[str] = None,
                 augment: bool = False):
        self.samples = list(samples)
        self.sample_rate = int(sample_rate)
        self.max_seconds = float(max_seconds)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.augment = bool(augment)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.samples)

    @property
    def labels(self):
        return [int(sample["label"]) for sample in self.samples]

    def _load_waveform(self, audio_path: Path) -> np.ndarray:
        cache = (_cache_path(self.cache_dir, audio_path, self.max_seconds)
                 if self.cache_dir else None)
        if cache and cache.exists():
            return np.load(cache).astype(np.float32)
        waveform = preprocess_waveform(
            decode_audio(audio_path, sample_rate=self.sample_rate),
            sample_rate=self.sample_rate,
            max_seconds=self.max_seconds,
        )
        if cache:
            # float16 halves the cache size; emotion models are insensitive to the extra noise.
            np.save(cache, waveform.astype(np.float16))
        return waveform

    def __getitem__(self, index):
        sample = self.samples[index]
        waveform = self._load_waveform(Path(sample["audio"]))
        if self.augment:
            waveform = augment_waveform(waveform)
        return {"waveform": waveform, "label": int(sample["label"])}


def make_audio_collate(feature_extractor, sample_rate: int = SAMPLE_RATE):
    """Pad a batch of waveforms and run the Hugging Face feature extractor."""

    def collate(batch):
        waveforms = [item["waveform"] for item in batch]
        encoded = feature_extractor(
            waveforms, sampling_rate=sample_rate, padding=True,
            return_tensors="pt", return_attention_mask=True,
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch],
                                         dtype=torch.long)
        return encoded

    return collate


def dataset_stats(samples: Sequence[dict]) -> dict:
    """Label distribution and path sanity summary for training logs."""
    labels = Counter(EMOTIONS[int(sample["label"])] for sample in samples)
    return {
        "samples": len(samples),
        "label_counts": dict(labels),
        "label_fractions": {key: round(value / len(samples), 4)
                            for key, value in labels.items()},
        "with_text": sum(1 for sample in samples if sample.get("text")),
    }
