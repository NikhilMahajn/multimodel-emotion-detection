"""Loads the voice model once and shares it across requests.

Uses the fine-tuned checkpoint if one exists, otherwise falls back to a pretrained Hugging Face
speech-emotion model (no training needed).

Environment variables
---------------------
``AUDIO_MODEL_PATH``        checkpoint path (default ``experiments/audio/best.pt``)
``AUDIO_PRETRAINED_MODEL``  Hugging Face fallback (default ``Dpngtm/wav2vec2-emotion-recognition``)
``AUDIO_DEVICE``            ``cpu`` or ``cuda`` (default: auto-detect)
``AUDIO_TEMPERATURE``       temperature for the pretrained fallback (default 1.0)
``AUDIO_MAX_SECONDS``       only score the first N seconds (default 10)
"""
import os
from functools import lru_cache
from pathlib import Path

from backend.models.audio_model import (PRETRAINED_AUDIO_DEFAULT, AudioEmotionPredictor,
                                        PretrainedAudioPredictor)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def audio_checkpoint_path() -> Path:
    return Path(os.getenv("AUDIO_MODEL_PATH", PROJECT_ROOT / "experiments" / "audio" / "best.pt"))


@lru_cache(maxsize=1)
def get_audio_predictor():
    path = audio_checkpoint_path()
    device = os.getenv("AUDIO_DEVICE") or None
    if path.exists():
        return AudioEmotionPredictor(path, device=device)
    return PretrainedAudioPredictor(
        os.getenv("AUDIO_PRETRAINED_MODEL", PRETRAINED_AUDIO_DEFAULT),
        device=device,
        temperature=float(os.getenv("AUDIO_TEMPERATURE", "1.0")),
        max_seconds=float(os.getenv("AUDIO_MAX_SECONDS", "10")),
    )


def get_audio_model_info() -> dict:
    """Metadata for ``GET /audio/model-info`` (also useful in logs/experiment reports)."""
    predictor = get_audio_predictor()
    info = predictor.info() if hasattr(predictor, "info") else {}
    checkpoint = audio_checkpoint_path()
    info.update({
        "checkpoint_path": str(checkpoint),
        "checkpoint_used": checkpoint.exists(),
    })
    return info
