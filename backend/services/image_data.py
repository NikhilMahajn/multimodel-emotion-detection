"""Generic image-emotion dataset loading, image/video datasets and batching.

The image pipeline accepts either MELD clips (``datasets/MELD.Raw``) or a manifest CSV of still
images, so the same trainer can be adapted to in-domain data (e.g. counselling video frames).  A
frame is extracted from video clips with ffmpeg and cached as JPEG when ``cache_dir`` is provided;
otherwise every epoch would re-extract the same frame.

Expected manifest columns (names are configurable):

* ``image``: path to an image or video file (absolute, or relative to the CSV / ``image_root``);
* ``label``: emotion label, normalised through the shared label aliases;
* optionally ``text`` and ``context`` for later multimodal fusion experiments.

Rows with an unknown label or a missing media file are skipped with a warning.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset

from backend.models.image_model import (VIDEO_SUFFIXES, load_image_source,
                                        normalize_image_label)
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
    return normalize_image_label(raw)


def load_image_manifest(
    path,
    *,
    image_col: str = "image",
    label_col: str = "label",
    text_col: Optional[str] = None,
    context_col: Optional[str] = None,
    image_root: Optional[str] = None,
    label_map: Optional[Mapping[str, str]] = None,
    encoding: Optional[str] = None,
) -> list[dict]:
    """Load a CSV manifest and return ``{"image", "label", ...}`` samples."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image manifest not found: {path}")
    df = read_csv(path, encoding=encoding)

    if text_col is None and "text" in df.columns:
        text_col = "text"
    missing = [col for col in (image_col, label_col) if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}; found {list(df.columns)}")
    for col in (text_col, context_col):
        if col and col not in df.columns:
            raise ValueError(f"{path} has no column {col!r}; found {list(df.columns)}")

    base = Path(image_root) if image_root else path.parent
    samples: list[dict] = []
    skipped: Counter[str] = Counter()

    for _, row in df.iterrows():
        raw_media = row[image_col]
        if _is_missing(raw_media) or not str(raw_media).strip():
            skipped["empty_image"] += 1
            continue
        media_path = Path(str(raw_media).strip())
        if not media_path.is_absolute():
            media_path = base / media_path
        if not media_path.exists():
            skipped["missing_image"] += 1
            continue

        label = _map_label(row[label_col], label_map)
        if label is None:
            skipped[str(row[label_col]).strip().lower()] += 1
            continue

        sample = {
            "image": str(media_path),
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
        raise ValueError(f"No usable image samples in {path} (image column={image_col!r})")
    return samples


def augment_image(image: Image.Image, rng: Optional[np.random.Generator] = None) -> Image.Image:
    """Light, label-preserving augmentation: mirroring and colour/brightness jitter."""
    rng = rng or np.random.default_rng()
    out = image.convert("RGB")
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    if rng.random() < 0.5:
        out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.85, 1.15)))
    if rng.random() < 0.5:
        out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.85, 1.15)))
    if rng.random() < 0.2:
        out = ImageEnhance.Color(out).enhance(float(rng.uniform(0.8, 1.2)))
    return out.convert("RGB")


class ImageEmotionDataset(Dataset):
    """Returns ``{"image": PIL image, "label": int}`` for each sample.

    ``cache_dir`` is strongly recommended for MELD: the first epoch extracts one frame per clip
    with ffmpeg, later epochs load the cached JPEG instead.
    """

    def __init__(self, samples: Sequence[dict], frame_position: float = 0.5,
                 cache_dir: Optional[str] = None, augment: bool = False):
        self.samples = list(samples)
        self.frame_position = float(frame_position)
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.augment = bool(augment)
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.samples)

    @property
    def labels(self):
        return [int(sample["label"]) for sample in self.samples]

    def __getitem__(self, index):
        sample = self.samples[index]
        image = load_image_source(
            Path(sample["image"]),
            frame_position=self.frame_position,
            frame_cache_dir=self.cache_dir,
        )
        if self.augment:
            image = augment_image(image)
        return {"image": image, "label": int(sample["label"])}


def make_image_collate(image_processor):
    """Run the Hugging Face image processor over a batch of PIL images."""

    def collate(batch):
        images = [item["image"] for item in batch]
        encoded = image_processor(images=images, return_tensors="pt")
        encoded["labels"] = torch.tensor([item["label"] for item in batch],
                                         dtype=torch.long)
        return encoded

    return collate


def dataset_stats(samples: Sequence[dict]) -> dict:
    """Label distribution and media-type summary for training logs."""
    labels = Counter(EMOTIONS[int(sample["label"])] for sample in samples)
    videos = sum(
        1 for sample in samples
        if Path(sample["image"]).suffix.lower() in VIDEO_SUFFIXES
    )
    return {
        "samples": len(samples),
        "label_counts": dict(labels),
        "label_fractions": {key: round(value / len(samples), 4)
                            for key, value in labels.items()},
        "with_text": sum(1 for sample in samples if sample.get("text")),
        "videos": videos,
    }
