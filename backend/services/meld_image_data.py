"""MELD image loading: maps dialogue/utterance IDs to raw video clips or extracted frames.

MELD ships each utterance as an ``.mp4`` clip named ``dia{Dialogue_ID}_utt{Utterance_ID}.mp4``.
The archive keeps the splits in different folders::

    train/train_splits/
    dev/dev_splits_complete/
    test/output_repeated_splits_test/

This loader resolves those layouts and returns samples with the same seven-label space as the text
and voice pipelines.  The image dataset extracts one frame from each clip with ffmpeg (see
:func:`backend.models.image_model.extract_video_frame`).  ``text``/``context`` are included when
available so a future fusion model can use the matching transcript.
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from backend.models.image_model import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from backend.services.meld_text_data import EMO2ID, _clean, _resolve_csv
from backend.services.text_data import read_csv

logger = logging.getLogger(__name__)

_MEDIA_SUFFIXES = set(IMAGE_SUFFIXES) | set(VIDEO_SUFFIXES)
_SPLIT_DIRS = {
    "train": ("train/train_splits", "train"),
    "dev": ("dev/dev_splits_complete", "dev"),
    "test": ("test/output_repeated_splits_test", "test"),
}


def _media_dir(root: Path, split: str) -> Path:
    bases = [root]
    if (root / "MELD.Raw").is_dir():
        bases.append(root / "MELD.Raw")
    for base in bases:
        for relative in _SPLIT_DIRS[split]:
            candidate = base / relative
            if candidate.is_dir():
                return candidate
    return root / _SPLIT_DIRS[split][0]


def _index_media(media_dir: Path) -> dict[str, Path]:
    """Map ``dia123_utt4`` -> media path.  The first match wins for duplicated splits."""
    index: dict[str, Path] = {}
    if not media_dir.is_dir():
        return index
    for path in media_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in _MEDIA_SUFFIXES:
            index.setdefault(path.stem, path)
    return index


def load_meld_image(root, split: str = "train") -> list[dict]:
    """Load MELD image/video samples for ``split`` in ``train/dev/test``.

    ``root`` is the folder containing ``train/``, ``dev/`` and ``test/`` (normally
    ``datasets/MELD.Raw``).  Rows without a matching clip or with an unknown label are skipped
    with a warning.
    """
    if split not in ("train", "dev", "test"):
        raise ValueError(f"split must be train/dev/test, got {split!r}")
    root = Path(root)
    csv_path = _resolve_csv(root, split)
    df = read_csv(csv_path)
    required = {"Utterance", "Speaker", "Emotion", "Dialogue_ID", "Utterance_ID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns {sorted(missing)}")
    df = df.sort_values(["Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)

    media_dir = _media_dir(root, split)
    media_index = _index_media(media_dir)
    if not media_index:
        raise FileNotFoundError(
            f"No image/video clips found under {media_dir}. Extract MELD clips or train from an "
            f"image manifest instead."
        )

    samples: list[dict] = []
    skipped: Counter[str] = Counter()
    for dialogue_id, group in df.groupby("Dialogue_ID", sort=False):
        utterances: list[str] = []
        for speaker, utterance in zip(group["Speaker"], group["Utterance"]):
            text = _clean(utterance)
            utterances.append(f"{speaker}: {text}")

        for i, (row, raw_emotion) in enumerate(
            zip(group.itertuples(index=False), group["Emotion"])
        ):
            emotion = str(raw_emotion).strip().lower()
            if emotion not in EMO2ID:
                skipped[emotion] += 1
                continue
            try:
                utterance_id = int(getattr(row, "Utterance_ID"))
            except (TypeError, ValueError):
                skipped["bad_utterance_id"] += 1
                continue
            stem = f"dia{int(dialogue_id)}_utt{utterance_id}"
            media_path = media_index.get(stem)
            if media_path is None:
                skipped["missing_image"] += 1
                continue

            samples.append({
                "image": str(media_path),
                "label": EMO2ID[emotion],
                "text": utterances[i],
                "context": utterances[:i],
                "dialogue_id": int(dialogue_id),
                "utterance_id": utterance_id,
            })

    if skipped:
        logger.warning(
            "Skipped %d MELD image row(s) in %s: %s",
            sum(skipped.values()), split, dict(skipped.most_common(10)),
        )
    if not samples:
        raise ValueError(f"No usable MELD image samples found for split {split!r}")
    return samples
