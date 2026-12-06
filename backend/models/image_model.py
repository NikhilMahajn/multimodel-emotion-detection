"""Image emotion model: ViT-style encoder + projection + classifier, and inference wrappers.

The image pipeline mirrors the text and voice pipelines so all three modalities can be fused later:

* **Same label order.**  Every model predicts the seven ``EMOTIONS`` from
  :mod:`backend.models.text_model`, in that order.
* **A 256-d projection** for fine-tuned checkpoints, intended as the fusion embedding.  The
  zero-training Hugging Face fallback returns a pooled encoder state instead (768-d for the
  default ViT), so check ``GET /image/model-info`` before wiring fusion.
* **Calibration** (temperature scaling + optional class-prior correction) fitted on the dev split,
  so confidence and the uncertainty flag are meaningful.
* **Images and video frames.**  Still images are decoded with Pillow.  MELD stores short videos;
  :func:`extract_video_frame` pulls one frame with the system ``ffmpeg`` binary so the same
  trainer/evaluator can use the existing MELD clips.
* **A no-training fallback.**  If ``experiments/image/best.pt`` is absent, a pretrained facial
  expression model is used and its labels are mapped onto the shared seven-emotion space.

Facial expressions are not a measurement of a person's mental state.  Keep the disclaimers in the
API route and do not treat these predictions as a clinical risk assessment.

Labels are MELD's seven emotions.  Keep the order identical across text / audio / image / fusion
models.
"""
from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from transformers import (AutoConfig, AutoImageProcessor, AutoModel,
                          AutoModelForImageClassification)

from backend.models.text_model import (EMOTIONS, build_prediction, calibrate_logits,
                                       try_normalize_label)

# A facial-expression model whose labels map cleanly onto EMOTIONS.
PRETRAINED_IMAGE_DEFAULT = "dima806/facial_emotions_image_detection"

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpeg", ".mpg")

# Reject decompression bombs and absurd uploads before they reach the model.
MAX_IMAGE_PIXELS = 40_000_000

DEFAULT_IMAGE_CONFIG = dict(
    model_name="google/vit-base-patch16-224-in21k",
    num_labels=len(EMOTIONS),
    labels=list(EMOTIONS),
    proj_dim=256,
    dropout=0.1,
    pooling="cls",             # "cls" | "mean" | "attention"
    frame_position=0.5,        # seconds into a video clip used when extracting a frame
    temperature=1.0,           # fitted on dev (temperature scaling)
    class_prior=None,          # train label distribution, used for prior correction
    prior_strength=0.0,        # 0 = off, 1 = fully remove the observed prior
    uncertainty_min_confidence=0.45,
    uncertainty_max_entropy=0.80,
    top_k=3,
)

# Config entries that change the architecture (and therefore the state-dict shapes).
_IMAGE_MODEL_KEYS = ("model_name", "num_labels", "proj_dim", "dropout", "pooling")
POOLING_CHOICES = ("cls", "mean", "attention")

ImageSource = Union[str, Path, bytes, bytearray, memoryview, Image.Image]


class ImageDecodeError(RuntimeError):
    """Raised when Pillow/ffmpeg cannot turn an input into an RGB image."""


def normalize_image_label(label) -> Optional[str]:
    """Map a raw facial-expression label onto one of ``EMOTIONS``. Returns None if unknown."""
    return try_normalize_label(label)


def map_pretrained_image_labels(
    id2label: Mapping,
) -> tuple[list[list[int]], dict[int, str], list[str]]:
    """Map a pretrained model's ``id2label`` onto the shared seven-label order.

    Returns ``(groups, mapping, unmapped)`` where ``groups[target_idx]`` lists the source label
    indices that map to ``EMOTIONS[target_idx]``.  Several source labels can collapse onto one
    target, so the caller should sum their probabilities.
    """
    groups: list[list[int]] = [[] for _ in EMOTIONS]
    mapping: dict[int, str] = {}
    unmapped: list[str] = []
    for raw_idx, raw_label in sorted(id2label.items(), key=lambda item: int(item[0])):
        target = normalize_image_label(raw_label)
        if target is None:
            unmapped.append(str(raw_label))
            continue
        idx = int(raw_idx)
        groups[EMOTIONS.index(target)].append(idx)
        mapping[idx] = target
    return groups, mapping, unmapped


def _open_image(handle) -> Image.Image:
    with Image.open(handle) as raw:
        raw.load()
        image = ImageOps.exif_transpose(raw)
        image.load()
        return image.convert("RGB")


def decode_image(source: ImageSource, max_pixels: int = MAX_IMAGE_PIXELS) -> Image.Image:
    """Decode a path, raw upload bytes, or a PIL image into an RGB image."""
    try:
        if isinstance(source, Image.Image):
            image = source.convert("RGB")
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            image = _open_image(path)
        elif isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
            if not data:
                raise ImageDecodeError("Uploaded image is empty.")
            image = _open_image(io.BytesIO(data))
        else:
            raise TypeError(f"Unsupported image source type: {type(source)!r}")
    except ImageDecodeError:
        raise
    except FileNotFoundError:
        raise
    except Exception as exc:  # Pillow raises several format-specific exceptions
        raise ImageDecodeError(f"Could not decode image: {exc}") from exc

    width, height = image.size
    if width < 2 or height < 2:
        raise ImageDecodeError(f"Image is too small ({width}x{height}).")
    if width * height > int(max_pixels):
        raise ImageDecodeError(
            f"Image is too large ({width}x{height}); the limit is {int(max_pixels):,} pixels."
        )
    return image


def image_metadata(image: Image.Image) -> dict:
    return {"width": int(image.width), "height": int(image.height), "mode": image.mode}


def _processor_size(processor) -> dict:
    """Return the image processor size as a plain JSON-serialisable dict."""
    size = getattr(processor, "size", None)
    if size is None:
        return {}
    try:
        return {str(key): value for key, value in dict(size).items()}
    except (TypeError, ValueError):
        return {"size": str(size)}


def _frame_cache_path(cache_dir: Path, source, position: float) -> Path:
    if isinstance(source, (str, Path)):
        key = f"{Path(source).resolve()}|{float(position):.3f}"
        name = Path(source).stem
    else:
        key = f"{hashlib.sha1(bytes(source)).hexdigest()}|{float(position):.3f}"
        name = "frame"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{name}-{digest}.jpg"


def _ffmpeg_frame(video_path: Path, position: float, output_path: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ImageDecodeError(
            "ffmpeg was not found. Install it (e.g. `sudo apt install ffmpeg`) so the image "
            "pipeline can extract frames from video clips."
        )
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-ss", f"{max(0.0, position):.3f}",
        "-i", str(video_path), "-frames:v", "1", "-q:v", "2", "-y", str(output_path),
    ]
    try:
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=60
        )
    except subprocess.TimeoutExpired:
        raise ImageDecodeError(
            f"Timed out extracting a frame from {video_path.name}; the file may be corrupt."
        ) from None
    return result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0


def extract_video_frame(source, position: float = 0.5,
                        cache_dir: Optional[str] = None) -> Image.Image:
    """Extract one frame from a video path/bytes and return it as an RGB image.

    ``position`` is seconds from the start.  Very short clips can fail at the requested position;
    the function retries at the first frame.  When ``cache_dir`` is set, the JPEG frame is reused
    on later calls (recommended for MELD training/evaluation).
    """
    if isinstance(source, (str, Path)):
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        cleanup_input = False
        cache_dir_path = Path(cache_dir) if cache_dir else None
    elif isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if not data:
            raise ImageDecodeError("Video input is empty.")
        tmp_input = tempfile.NamedTemporaryFile(suffix=".video", delete=False)
        tmp_input.write(data)
        tmp_input.close()
        video_path = Path(tmp_input.name)
        cleanup_input = True
        cache_dir_path = Path(cache_dir) if cache_dir else None
    else:
        raise TypeError(f"Unsupported video source type: {type(source)!r}")

    cache = None
    if cache_dir_path:
        cache_dir_path.mkdir(parents=True, exist_ok=True)
        cache = _frame_cache_path(cache_dir_path, source, position)
        if cache.exists():
            if cleanup_input:
                video_path.unlink(missing_ok=True)
            return decode_image(cache)

    tmp_output = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    tmp_output.close()
    output_path = Path(tmp_output.name)
    try:
        ok = _ffmpeg_frame(video_path, position, output_path)
        if not ok and position > 0:
            ok = _ffmpeg_frame(video_path, 0.0, output_path)
        if not ok:
            raise ImageDecodeError(
                f"Could not extract a frame from {video_path.name}; the file may be corrupt."
            )
        image = decode_image(output_path)
        if cache is not None:
            image.save(cache, format="JPEG", quality=95)
        return image
    finally:
        output_path.unlink(missing_ok=True)
        if cleanup_input:
            video_path.unlink(missing_ok=True)


def load_image_source(source: ImageSource, frame_position: float = 0.5,
                      frame_cache_dir: Optional[str] = None) -> Image.Image:
    """Load an image, or extract a frame when the path points at a video file."""
    if isinstance(source, (str, Path)) and Path(source).suffix.lower() in VIDEO_SUFFIXES:
        return extract_video_frame(source, position=frame_position, cache_dir=frame_cache_dir)
    return decode_image(source)


class ImageEmotionModel(nn.Module):
    """Vision transformer/encoder -> pooling -> projection -> classifier."""

    def __init__(self, model_name="google/vit-base-patch16-224-in21k", num_labels=7,
                 proj_dim=256, dropout=0.1, pooling="cls", pretrained=True):
        super().__init__()
        if pooling not in POOLING_CHOICES:
            raise ValueError(f"pooling must be one of {POOLING_CHOICES}, got {pooling!r}")

        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:  # architecture only; weights come from our own checkpoint
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))

        hidden = int(
            getattr(self.encoder.config, "hidden_size", 0)
            or getattr(self.encoder.config, "projection_dim", 0)
            or 0
        )
        if not hidden:
            raise ValueError(f"Could not infer the hidden size of {model_name!r}.")
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, proj_dim)
        self.act = nn.GELU()
        self.classifier = nn.Linear(proj_dim, num_labels)
        if pooling == "attention":
            self.attention_pool = nn.Linear(hidden, 1)

    def _pool(self, hidden_state):
        if self.pooling == "cls":
            return hidden_state[:, 0]
        if self.pooling == "mean":
            return hidden_state.mean(dim=1)
        scores = self.attention_pool(hidden_state).squeeze(-1)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (hidden_state * weights).sum(dim=1)

    def forward(self, pixel_values, **_):
        outputs = self.encoder(pixel_values=pixel_values)
        hidden_state = outputs.last_hidden_state
        if hidden_state.ndim != 3:
            raise ValueError(
                f"Expected a token sequence from the vision encoder, got shape "
                f"{tuple(hidden_state.shape)}. Use a ViT/DINO-style backbone."
            )
        pooled = self._pool(hidden_state)
        z = self.act(self.proj(self.dropout(pooled)))
        logits = self.classifier(self.dropout(z))
        return {"logits": logits, "embedding": z}


def save_image_checkpoint(model: ImageEmotionModel, cfg: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg}, path)


def load_image_checkpoint(path, device=None) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Image checkpoint not found at {path}. Train one with "
            f"`python backend/training/train_image.py`, or unset IMAGE_MODEL_PATH to use the "
            f"pretrained Hugging Face fallback."
        )
    try:
        return torch.load(path, map_location=device or "cpu", weights_only=True)
    except TypeError:  # torch < 2.0 has no weights_only
        return torch.load(path, map_location=device or "cpu")


def _pool_hidden_state(hidden_state: torch.Tensor) -> torch.Tensor:
    """Pool the final hidden state from vision models with different output shapes."""
    if hidden_state.ndim == 3:
        return hidden_state[:, 0]
    if hidden_state.ndim == 4:
        return hidden_state.mean(dim=(2, 3))
    return hidden_state.reshape(hidden_state.shape[0], -1)


class BaseImagePredictor:
    """Shared input handling and response building for checkpoint and pretrained predictors."""

    cfg: dict
    device: str
    image_processor: object

    def _load(self, source: ImageSource) -> Image.Image:
        return load_image_source(
            source,
            frame_position=float(self.cfg.get("frame_position", 0.5)),
        )

    def _predict_images(self, images: Sequence[Image.Image], return_embedding: bool,
                        calibrated: bool):
        raise NotImplementedError

    def predict_proba(self, items, batch_size: int = 16, return_embedding: bool = False,
                      calibrated: bool = True):
        """``items``: image paths, video paths, raw bytes, or PIL images. Returns ``[N, 7]``."""
        items = list(items)
        labels = self.cfg["labels"]
        if not items:
            probs = np.zeros((0, len(labels)), dtype=float)
            if return_embedding:
                return probs, np.zeros((0, int(self.cfg.get("embedding_dim", 0))), dtype=float)
            return probs

        probs, embeddings = [], []
        for start in range(0, len(items), batch_size):
            images = [self._load(item) for item in items[start:start + batch_size]]
            batch_probs, batch_emb = self._predict_images(
                images, return_embedding=return_embedding, calibrated=calibrated
            )
            probs.append(batch_probs)
            if return_embedding:
                embeddings.append(batch_emb)
        probs = np.concatenate(probs, axis=0)
        if return_embedding:
            return probs, np.concatenate(embeddings, axis=0)
        return probs

    def predict(self, source: ImageSource, return_embedding: bool = False) -> dict:
        image = self._load(source)
        probs, embedding = self._predict_images(
            [image], return_embedding=return_embedding, calibrated=True
        )
        result = build_prediction(
            self.cfg, probs[0], embedding[0] if return_embedding else None
        )
        result["image"] = image_metadata(image)
        return result


class ImageEmotionPredictor(BaseImagePredictor):
    """Loads a fine-tuned checkpoint and runs calibrated image inference."""

    def __init__(self, checkpoint, device: Optional[str] = None):
        ckpt = load_image_checkpoint(checkpoint)
        self.cfg = {**DEFAULT_IMAGE_CONFIG, **ckpt.get("config", {})}
        self.cfg["labels"] = list(self.cfg.get("labels") or EMOTIONS)
        self.cfg["num_labels"] = len(self.cfg["labels"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_processor = AutoImageProcessor.from_pretrained(self.cfg["model_name"])
        self.model = ImageEmotionModel(
            **{key: self.cfg[key] for key in _IMAGE_MODEL_KEYS}, pretrained=False
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.labels = self.cfg["labels"]
        self.cfg["embedding_dim"] = int(self.cfg["proj_dim"])

    @torch.no_grad()
    def _predict_images(self, images, return_embedding: bool, calibrated: bool):
        encoded = self.image_processor(images=list(images), return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        out = self.model(**encoded)
        logits = out["logits"].float().cpu()
        if calibrated:
            logits = calibrate_logits(logits, self.cfg)
        probs = torch.softmax(logits, dim=-1).numpy()
        embeddings = out["embedding"].float().cpu().numpy() if return_embedding else None
        return probs, embeddings

    def info(self) -> dict:
        return {
            "backend": "finetuned-checkpoint",
            "model_name": self.cfg["model_name"],
            "labels": list(self.labels),
            "device": self.device,
            "pooling": self.cfg.get("pooling", "cls"),
            "embedding_dim": int(self.cfg.get("proj_dim", 256)),
            "image_size": _processor_size(self.image_processor),
            "frame_position": float(self.cfg.get("frame_position", 0.5)),
            "calibration": {
                "temperature": float(self.cfg.get("temperature", 1.0) or 1.0),
                "prior_strength": float(self.cfg.get("prior_strength", 0.0) or 0.0),
                "has_class_prior": self.cfg.get("class_prior") is not None,
            },
        }


class PretrainedImagePredictor(BaseImagePredictor):
    """No-training fallback using a pretrained facial-expression classifier.

    The model's own labels are mapped onto the shared seven-emotion space and its probabilities
    renormalised.  Its embedding is the pooled final encoder state (768-d for the default ViT),
    not the 256-d projection used by fine-tuned checkpoints.
    """

    def __init__(self, model_name: str = PRETRAINED_IMAGE_DEFAULT,
                 device: Optional[str] = None, temperature: float = 1.0):
        self.cfg = {
            **DEFAULT_IMAGE_CONFIG,
            "model_name": model_name,
            "labels": list(EMOTIONS),
            "num_labels": len(EMOTIONS),
            "temperature": float(temperature),
        }
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self.labels = list(EMOTIONS)

        id2label = {
            int(idx): str(label).lower()
            for idx, label in self.model.config.id2label.items()
        }
        groups, mapping, unmapped = map_pretrained_image_labels(id2label)
        if not any(groups):
            raise ValueError(
                f"{model_name} has labels {sorted(id2label.values())}; none map onto "
                f"{EMOTIONS}. Use a facial-expression model or add a label mapping."
            )
        self._label_groups = groups
        self._source_labels = id2label
        self._label_mapping = mapping
        self._unmapped_labels = unmapped
        self.cfg["embedding_dim"] = int(
            getattr(self.model.config, "hidden_size", 0)
            or getattr(self.model.config, "projection_dim", 0)
            or 0
        )

    @torch.no_grad()
    def _predict_images(self, images, return_embedding: bool, calibrated: bool):
        encoded = self.image_processor(images=list(images), return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        out = self.model(**encoded, output_hidden_states=return_embedding)
        logits = out.logits.float().cpu()
        if calibrated:
            logits = calibrate_logits(logits, self.cfg)
        source_probs = torch.softmax(logits, dim=-1).numpy()

        # Sum source-label probabilities into the shared seven-label space.  This also handles
        # models with duplicate targets (e.g. `calm` and `neutral` both mapping to neutral).
        probs = np.zeros((len(images), len(EMOTIONS)), dtype=float)
        for target_idx, source_indices in enumerate(self._label_groups):
            if source_indices:
                probs[:, target_idx] = source_probs[:, source_indices].sum(axis=1)
        totals = probs.sum(axis=1, keepdims=True)
        probs = np.divide(probs, totals, out=probs, where=totals > 0)
        zero_rows = totals.reshape(-1) <= 0
        if zero_rows.any():
            probs[zero_rows] = 1.0 / len(EMOTIONS)

        embeddings = None
        if return_embedding and out.hidden_states is not None:
            embeddings = _pool_hidden_state(out.hidden_states[-1]).float().cpu().numpy()
        return probs, embeddings

    def info(self) -> dict:
        return {
            "backend": "pretrained-huggingface",
            "model_name": self.cfg["model_name"],
            "labels": list(EMOTIONS),
            "source_labels": [self._source_labels[int(idx)]
                              for idx in sorted(self._source_labels)],
            "label_mapping": {
                self._source_labels[int(idx)]: target
                for idx, target in sorted(self._label_mapping.items())
            },
            "unmapped_source_labels": list(self._unmapped_labels),
            "device": self.device,
            "image_size": _processor_size(self.image_processor),
            "embedding_dim": int(self.cfg.get("embedding_dim", 0)),
            "calibration": {
                "temperature": float(self.cfg.get("temperature", 1.0) or 1.0),
                "prior_strength": 0.0,
                "has_class_prior": False,
            },
        }
