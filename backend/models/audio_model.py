"""Voice emotion model: Wav2Vec2 encoder + projection + classifier, and inference wrappers.

The voice pipeline mirrors the text pipeline so the two modalities can be fused later:

* **Same label order.**  Every model predicts the seven ``EMOTIONS`` from
  :mod:`backend.models.text_model`, in that order.
* **A 256-d projection** for fine-tuned checkpoints, intended as the fusion embedding.  The
  zero-training Hugging Face fallback returns a pooled encoder state instead (768-d for the
  default model), so check ``GET /audio/model-info`` before wiring fusion.
* **Calibration** (temperature scaling + optional class-prior correction) fitted on the dev split,
  so confidence and the uncertainty flag are meaningful.
* **No librosa/torchaudio dependency.**  Audio is decoded with the system ``ffmpeg`` binary into
  16 kHz mono float32, which also handles the MELD ``.mp4`` clips and browser recordings
  (``.webm``/``.ogg``).
* **A no-training fallback.**  If ``experiments/audio/best.pt`` is absent, a pretrained speech
  emotion model is used and its labels are mapped onto the shared seven-emotion space.

Labels are MELD's seven emotions.  Keep the order identical across text / audio / visual / fusion
models.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (AutoConfig, AutoFeatureExtractor, AutoModel,
                          AutoModelForAudioClassification)

from backend.models.text_model import (EMOTIONS, build_prediction, calibrate_logits,
                                       try_normalize_label)

# Audio models operate on 16 kHz mono waveforms; ffmpeg resamples everything to this rate.
SAMPLE_RATE = 16000

# A model that predicts the seven RAVDESS-style categories.  It needs no training and maps cleanly
# onto EMOTIONS (angry->anger, calm->neutral, ..., surprised->surprise).
PRETRAINED_AUDIO_DEFAULT = "Dpngtm/wav2vec2-emotion-recognition"

# Common spellings/abbreviations used by audio emotion checkpoints (RAVDESS, IEMOCAP, SUPB-ER).
AUDIO_LABEL_ALIASES = {
    "ang": "anger",
    "angry": "anger",
    "fea": "fear",
    "fearful": "fear",
    "hap": "joy",
    "happy": "joy",
    "neu": "neutral",
    "calm": "neutral",
    "sad": "sadness",
    "dis": "disgust",
    "disgusted": "disgust",
    "sur": "surprise",
    "surprised": "surprise",
}

DEFAULT_AUDIO_CONFIG = dict(
    model_name="facebook/wav2vec2-base",
    num_labels=len(EMOTIONS),
    labels=list(EMOTIONS),
    proj_dim=256,
    dropout=0.1,
    pooling="mean",            # "mean" | "attention" | "max"
    max_seconds=10.0,          # only the first N seconds are scored
    min_seconds=0.05,
    sample_rate=SAMPLE_RATE,
    freeze_feature_extractor=True,
    temperature=1.0,           # fitted on dev (temperature scaling)
    class_prior=None,          # train label distribution, used for prior correction
    prior_strength=0.0,        # 0 = off, 1 = fully remove the observed prior
    uncertainty_min_confidence=0.45,
    uncertainty_max_entropy=0.80,
    top_k=3,
)

# Config entries that change the architecture (and therefore the state-dict shapes).
_AUDIO_MODEL_KEYS = ("model_name", "num_labels", "proj_dim", "dropout", "pooling",
                     "freeze_feature_extractor")
POOLING_CHOICES = ("mean", "attention", "max")

AudioSource = Union[str, Path, bytes, bytearray, memoryview, np.ndarray]


class AudioDecodeError(RuntimeError):
    """Raised when ffmpeg cannot turn an input file/bytes into a waveform."""


def normalize_audio_label(label) -> Optional[str]:
    """Map a raw speech-emotion label onto one of ``EMOTIONS``. Returns None if unknown."""
    if label is None:
        return None
    key = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    if key in AUDIO_LABEL_ALIASES:
        return AUDIO_LABEL_ALIASES[key]
    return try_normalize_label(key)


def map_pretrained_labels(id2label: Mapping) -> tuple[list[list[int]], dict[int, str], list[str]]:
    """Map a pretrained model's ``id2label`` onto the shared seven-label order.

    Returns ``(groups, mapping, unmapped)`` where ``groups[target_idx]`` lists the source label
    indices that map to ``EMOTIONS[target_idx]``.  Several source labels can collapse onto one
    target (the 8-class RAVDESS models have both ``calm`` and ``neutral``), so the caller should
    sum their probabilities.
    """
    groups: list[list[int]] = [[] for _ in EMOTIONS]
    mapping: dict[int, str] = {}
    unmapped: list[str] = []
    for raw_idx, raw_label in sorted(id2label.items(), key=lambda item: int(item[0])):
        target = normalize_audio_label(raw_label)
        if target is None:
            unmapped.append(str(raw_label))
            continue
        idx = int(raw_idx)
        groups[EMOTIONS.index(target)].append(idx)
        mapping[idx] = target
    return groups, mapping, unmapped


def _resample_linear(waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Cheap resampling for in-memory arrays.

    File/bytes inputs already arrive at 16 kHz from ffmpeg.  This path only matters when a caller
    passes a numpy waveform recorded at another rate, and avoids adding scipy/librosa as a hard
    dependency.
    """
    if source_rate == target_rate or len(waveform) == 0:
        return waveform
    target_length = max(1, int(round(len(waveform) * target_rate / source_rate)))
    old_positions = np.linspace(0.0, 1.0, num=len(waveform), endpoint=False)
    new_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(new_positions, old_positions, waveform).astype(np.float32)


def preprocess_waveform(waveform, sample_rate: int = SAMPLE_RATE,
                        max_seconds: float = 10.0,
                        min_seconds: float = 0.05) -> np.ndarray:
    """Validate, downmix, resample and truncate a waveform for the model.

    The model only sees the first ``max_seconds`` of a clip.  That is intentional for dialogue
    utterances (and keeps long recordings from exhausting memory), but a long journal-style voice
    note should be split into windows by the caller.
    """
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim == 2:
        # Accept both (samples, channels) and (channels, samples).
        if wav.shape[1] <= 8 and wav.shape[0] > wav.shape[1]:
            wav = wav.mean(axis=1)
        else:
            wav = wav.mean(axis=0)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

    if sample_rate and int(sample_rate) != SAMPLE_RATE:
        wav = _resample_linear(wav, int(sample_rate), SAMPLE_RATE)

    if len(wav) < max(1, int(float(min_seconds) * SAMPLE_RATE)):
        raise ValueError(
            f"Audio is too short ({len(wav) / SAMPLE_RATE:.3f}s); "
            f"need at least {min_seconds}s."
        )
    limit = max(1, int(float(max_seconds) * SAMPLE_RATE))
    if len(wav) > limit:
        wav = wav[:limit]
    return np.ascontiguousarray(wav, dtype=np.float32)


def _decode_with_ffmpeg(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioDecodeError(
            "ffmpeg was not found. Install it (e.g. `sudo apt install ffmpeg`) so the voice "
            "pipeline can decode mp4/webm/wav/mp3 input."
        )
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sample_rate),
        "pipe:1",
    ]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check=False, timeout=60)
    except subprocess.TimeoutExpired:
        raise AudioDecodeError(
            f"Timed out decoding audio ({path.name}); the file may be corrupt or too large."
        ) from None
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        detail = message[-1] if message else "unknown ffmpeg error"
        raise AudioDecodeError(f"Could not decode audio ({path.name}): {detail}")
    waveform = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)
    if waveform.size == 0:
        raise AudioDecodeError(f"Decoded audio is empty ({path.name}).")
    return waveform


def decode_audio(source: AudioSource, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode a path, raw upload bytes, or an in-memory waveform into mono float32 audio.

    Paths and bytes are decoded with ffmpeg at ``sample_rate``.  A numpy array is treated as already
    containing samples at ``sample_rate`` (or 16 kHz when it is passed straight to
    :func:`preprocess_waveform`).
    """
    if isinstance(source, np.ndarray):
        return np.asarray(source, dtype=np.float32)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        return _decode_with_ffmpeg(path, sample_rate)
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if not data:
            raise AudioDecodeError("Uploaded audio is empty.")
        # ffmpeg detects the container from the contents, so the suffix is only a hint.  A real
        # temporary file is used (rather than piping) because some containers need seeking.
        tmp = tempfile.NamedTemporaryFile(suffix=".audio", delete=False)
        try:
            tmp.write(data)
            tmp.close()
            return _decode_with_ffmpeg(Path(tmp.name), sample_rate)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    raise TypeError(f"Unsupported audio source type: {type(source)!r}")


def _feature_attention_mask(encoder, hidden_state: torch.Tensor,
                            attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Convert the sample-level mask into the frame-level mask used by the encoder output."""
    if attention_mask is None:
        return torch.ones(hidden_state.shape[:2], dtype=torch.long,
                          device=hidden_state.device)
    attention_mask = attention_mask.to(hidden_state.device)
    feature_mask = getattr(encoder, "_get_feature_vector_attention_mask", None)
    if callable(feature_mask):
        try:
            return feature_mask(hidden_state.shape[1], attention_mask)
        except (AttributeError, RuntimeError, TypeError):
            pass
    # Conservative fallback: nearest-neighbour resize of the sample mask.
    resized = F.interpolate(
        attention_mask.unsqueeze(1).float(), size=hidden_state.shape[1], mode="nearest"
    ).squeeze(1)
    return (resized > 0.5).long()


def _mean_pool(hidden_state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).to(hidden_state.dtype)
    return (hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1e-6)


class AudioEmotionModel(nn.Module):
    """Wav2Vec2/HuBERT encoder -> pooling -> projection -> classifier."""

    def __init__(self, model_name="facebook/wav2vec2-base", num_labels=7, proj_dim=256,
                 dropout=0.1, pooling="mean", freeze_feature_extractor=True, pretrained=True):
        super().__init__()
        if pooling not in POOLING_CHOICES:
            raise ValueError(f"pooling must be one of {POOLING_CHOICES}, got {pooling!r}")

        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:  # architecture only; weights come from our own checkpoint
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))

        hidden = int(self.encoder.config.hidden_size)
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, proj_dim)
        self.act = nn.GELU()
        self.classifier = nn.Linear(proj_dim, num_labels)
        if pooling == "attention":
            self.attention_pool = nn.Linear(hidden, 1)

        self.freeze_feature_extractor = bool(freeze_feature_extractor)
        if self.freeze_feature_extractor:
            # The convolutional feature extractor is normally frozen while fine-tuning Wav2Vec2.
            feature_extractor = getattr(self.encoder, "feature_extractor", None)
            if feature_extractor is not None:
                for param in feature_extractor.parameters():
                    param.requires_grad = False

    def _pool(self, hidden_state, mask):
        if self.pooling == "mean":
            return _mean_pool(hidden_state, mask)
        if self.pooling == "max":
            masked = hidden_state.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
            return masked.amax(dim=1)
        scores = self.attention_pool(hidden_state).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (hidden_state * weights).sum(1)

    def forward(self, input_values, attention_mask=None, **_):
        encoder_out = self.encoder(input_values=input_values, attention_mask=attention_mask)
        hidden_state = encoder_out.last_hidden_state
        mask = _feature_attention_mask(self.encoder, hidden_state, attention_mask)
        pooled = self._pool(hidden_state, mask)
        z = self.act(self.proj(self.dropout(pooled)))
        logits = self.classifier(self.dropout(z))
        return {"logits": logits, "embedding": z}


def save_audio_checkpoint(model: AudioEmotionModel, cfg: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg}, path)


def load_audio_checkpoint(path, device=None) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Audio checkpoint not found at {path}. Train one with "
            f"`python backend/training/train_audio.py`, or unset AUDIO_MODEL_PATH to use the "
            f"pretrained Hugging Face fallback."
        )
    try:
        return torch.load(path, map_location=device or "cpu", weights_only=True)
    except TypeError:  # torch < 2.0 has no weights_only
        return torch.load(path, map_location=device or "cpu")


class BaseAudioPredictor:
    """Shared input handling and response building for checkpoint and pretrained predictors."""

    cfg: dict
    device: str
    feature_extractor: object

    def _load(self, source: AudioSource) -> np.ndarray:
        waveform = decode_audio(source) if not isinstance(source, np.ndarray) else source
        return preprocess_waveform(
            waveform,
            sample_rate=SAMPLE_RATE,
            max_seconds=float(self.cfg.get("max_seconds", 10.0)),
            min_seconds=float(self.cfg.get("min_seconds", 0.05)),
        )

    def _predict_waveforms(self, waveforms: Sequence[np.ndarray], return_embedding: bool,
                           calibrated: bool):
        raise NotImplementedError

    def predict_proba(self, items, batch_size: int = 8, return_embedding: bool = False,
                      calibrated: bool = True):
        """``items``: audio paths, raw bytes, or 16 kHz numpy waveforms. Returns ``[N, 7]``."""
        items = list(items)
        labels = self.cfg["labels"]
        if not items:
            probs = np.zeros((0, len(labels)), dtype=float)
            if return_embedding:
                return probs, np.zeros((0, int(self.cfg.get("embedding_dim", 0))), dtype=float)
            return probs

        probs, embeddings = [], []
        for start in range(0, len(items), batch_size):
            waveforms = [self._load(item) for item in items[start:start + batch_size]]
            batch_probs, batch_emb = self._predict_waveforms(
                waveforms, return_embedding=return_embedding, calibrated=calibrated
            )
            probs.append(batch_probs)
            if return_embedding:
                embeddings.append(batch_emb)
        probs = np.concatenate(probs, axis=0)
        if return_embedding:
            return probs, np.concatenate(embeddings, axis=0)
        return probs

    def predict(self, source: AudioSource, return_embedding: bool = False) -> dict:
        waveform = self._load(source)
        probs, embedding = self._predict_waveforms(
            [waveform], return_embedding=return_embedding, calibrated=True
        )
        result = build_prediction(
            self.cfg, probs[0], embedding[0] if return_embedding else None
        )
        result["audio"] = {
            "duration_seconds": round(len(waveform) / SAMPLE_RATE, 3),
            "sample_rate": SAMPLE_RATE,
            "max_seconds": float(self.cfg.get("max_seconds", 10.0)),
        }
        return result


class AudioEmotionPredictor(BaseAudioPredictor):
    """Loads a fine-tuned checkpoint and runs calibrated voice inference."""

    def __init__(self, checkpoint, device: Optional[str] = None):
        ckpt = load_audio_checkpoint(checkpoint)
        self.cfg = {**DEFAULT_AUDIO_CONFIG, **ckpt.get("config", {})}
        self.cfg["labels"] = list(self.cfg.get("labels") or EMOTIONS)
        self.cfg["num_labels"] = len(self.cfg["labels"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.cfg["model_name"])
        self.model = AudioEmotionModel(
            **{key: self.cfg[key] for key in _AUDIO_MODEL_KEYS}, pretrained=False
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.labels = self.cfg["labels"]
        self.cfg["embedding_dim"] = int(self.cfg["proj_dim"])

    @torch.no_grad()
    def _predict_waveforms(self, waveforms, return_embedding: bool, calibrated: bool):
        encoded = self.feature_extractor(
            list(waveforms), sampling_rate=SAMPLE_RATE, padding=True,
            return_tensors="pt", return_attention_mask=True,
        )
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
            "pooling": self.cfg.get("pooling", "mean"),
            "sample_rate": SAMPLE_RATE,
            "max_seconds": float(self.cfg.get("max_seconds", 10.0)),
            "embedding_dim": int(self.cfg.get("proj_dim", 256)),
            "freeze_feature_extractor": bool(
                self.cfg.get("freeze_feature_extractor", True)
            ),
            "calibration": {
                "temperature": float(self.cfg.get("temperature", 1.0) or 1.0),
                "prior_strength": float(self.cfg.get("prior_strength", 0.0) or 0.0),
                "has_class_prior": self.cfg.get("class_prior") is not None,
            },
        }


class PretrainedAudioPredictor(BaseAudioPredictor):
    """No-training fallback using a pretrained speech-emotion classifier.

    The model's own labels are mapped onto the shared seven-emotion space and its probabilities
    renormalised.  Its embedding is the mean-pooled final encoder state (768-d for the default
    model), not the 256-d projection used by fine-tuned checkpoints.
    """

    def __init__(self, model_name: str = PRETRAINED_AUDIO_DEFAULT,
                 device: Optional[str] = None, temperature: float = 1.0,
                 max_seconds: float = 10.0):
        self.cfg = {
            **DEFAULT_AUDIO_CONFIG,
            "model_name": model_name,
            "labels": list(EMOTIONS),
            "num_labels": len(EMOTIONS),
            "temperature": float(temperature),
            "max_seconds": float(max_seconds),
        }
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModelForAudioClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self.labels = list(EMOTIONS)

        id2label = {
            int(idx): str(label).lower()
            for idx, label in self.model.config.id2label.items()
        }
        groups, mapping, unmapped = map_pretrained_labels(id2label)
        if not any(groups):
            raise ValueError(
                f"{model_name} has labels {sorted(id2label.values())}; none map onto "
                f"{EMOTIONS}. Use a speech-emotion model or add a label mapping."
            )
        self._label_groups = groups
        self._source_labels = id2label
        self._label_mapping = mapping
        self._unmapped_labels = unmapped
        self.cfg["embedding_dim"] = int(
            getattr(self.model.config, "hidden_size", 0)
            or getattr(self.model.config, "classifier_proj_size", 0)
            or 0
        )

    def _encoder(self):
        return (getattr(self.model, "wav2vec2", None)
                or getattr(self.model, "base_model", None))

    @torch.no_grad()
    def _predict_waveforms(self, waveforms, return_embedding: bool, calibrated: bool):
        encoded = self.feature_extractor(
            list(waveforms), sampling_rate=SAMPLE_RATE, padding=True,
            return_tensors="pt", return_attention_mask=True,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        out = self.model(**encoded, output_hidden_states=return_embedding)
        logits = out.logits.float().cpu()
        if calibrated:
            logits = calibrate_logits(logits, self.cfg)
        source_probs = torch.softmax(logits, dim=-1).numpy()

        # Sum source-label probabilities into the shared seven-label space.  This also handles
        # models with both `calm` and `neutral` (both map to neutral).
        probs = np.zeros((len(waveforms), len(EMOTIONS)), dtype=float)
        for target_idx, source_indices in enumerate(self._label_groups):
            if source_indices:
                probs[:, target_idx] = source_probs[:, source_indices].sum(axis=1)
        totals = probs.sum(axis=1, keepdims=True)
        probs = np.divide(probs, totals, out=probs, where=totals > 0)
        # If a model had unmapped labels, renormalising keeps the row a probability distribution.
        zero_rows = totals.reshape(-1) <= 0
        if zero_rows.any():
            probs[zero_rows] = 1.0 / len(EMOTIONS)

        embeddings = None
        if return_embedding and out.hidden_states is not None:
            hidden = out.hidden_states[-1]
            mask = _feature_attention_mask(
                self._encoder(), hidden, encoded.get("attention_mask")
            )
            embeddings = _mean_pool(hidden, mask).float().cpu().numpy()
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
            "sample_rate": SAMPLE_RATE,
            "max_seconds": float(self.cfg.get("max_seconds", 10.0)),
            "embedding_dim": int(self.cfg.get("embedding_dim", 0)),
            "calibration": {
                "temperature": float(self.cfg.get("temperature", 1.0) or 1.0),
                "prior_strength": 0.0,
                "has_class_prior": False,
            },
        }
