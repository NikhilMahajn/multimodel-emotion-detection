"""Loads the image model once and shares it across requests.

Uses the fine-tuned checkpoint if one exists, otherwise falls back to a pretrained Hugging Face
facial-expression model (no training needed).

Environment variables
---------------------
``IMAGE_MODEL_PATH``        checkpoint path (default ``experiments/image/best.pt``)
``IMAGE_PRETRAINED_MODEL``  Hugging Face fallback (default ``dima806/facial_emotions_image_detection``)
``IMAGE_DEVICE``            ``cpu`` or ``cuda`` (default: auto-detect)
``IMAGE_TEMPERATURE``       temperature for the pretrained fallback (default 1.0)
"""
import os
from functools import lru_cache
from pathlib import Path

from backend.models.image_model import (PRETRAINED_IMAGE_DEFAULT, ImageEmotionPredictor,
                                        PretrainedImagePredictor)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def image_checkpoint_path() -> Path:
    return Path(os.getenv("IMAGE_MODEL_PATH", PROJECT_ROOT / "experiments" / "image" / "best.pt"))


@lru_cache(maxsize=1)
def get_image_predictor():
    path = image_checkpoint_path()
    device = os.getenv("IMAGE_DEVICE") or None
    if path.exists():
        return ImageEmotionPredictor(path, device=device)
    return PretrainedImagePredictor(
        os.getenv("IMAGE_PRETRAINED_MODEL", PRETRAINED_IMAGE_DEFAULT),
        device=device,
        temperature=float(os.getenv("IMAGE_TEMPERATURE", "1.0")),
    )


def get_image_model_info() -> dict:
    """Metadata for ``GET /image/model-info`` (also useful in logs/experiment reports)."""
    predictor = get_image_predictor()
    info = predictor.info() if hasattr(predictor, "info") else {}
    checkpoint = image_checkpoint_path()
    info.update({
        "checkpoint_path": str(checkpoint),
        "checkpoint_used": checkpoint.exists(),
    })
    return info
