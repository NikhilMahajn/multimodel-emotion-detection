"""Train the voice emotion model on MELD clips or a manifest CSV.

The trainer mirrors ``train_text.py``: macro-F1 selection, focal loss with class weights, layer-wise
learning-rate decay, dev-set calibration and an untouched test evaluation.  A Wav2Vec2 backbone is
fine-tuned with mean/attention pooling and a 256-d projection (the fusion embedding).

Examples
--------
Fine-tune on MELD audio (a GPU is strongly recommended; CPU works but is slow)::

    python backend/training/train_audio.py --dataset meld --epochs 5 --batch-size 8 \\
        --cache-dir experiments/audio/cache --num-workers 4

Adapt to a counselling/support voice dataset described by a manifest CSV::

    python backend/training/train_audio.py --dataset manifest \\
        --train-csv data/train.csv --dev-csv data/dev.csv --test-csv data/test.csv \\
        --audio-col path --label-col emotion --audio-root data/audio \\
        --output experiments/audio-mh

Evaluate afterwards::

    python backend/training/evaluate_audio.py --checkpoint experiments/audio/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

PROJECT_ROOT = next(
    p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    if (p / "backend").is_dir()
)
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import AutoFeatureExtractor, get_linear_schedule_with_warmup

from backend.models.audio_model import (DEFAULT_AUDIO_CONFIG, SAMPLE_RATE, AudioEmotionModel,
                                        calibrate_logits, save_audio_checkpoint)
from backend.models.text_model import EMOTIONS
from backend.services.audio_data import (AudioEmotionDataset, dataset_stats,
                                         load_audio_manifest, make_audio_collate)
from backend.services.meld_audio_data import load_meld_audio
from backend.training.metrics import evaluate_probs


# --------------------------------------------------------------------------- #
# Losses / metrics
# --------------------------------------------------------------------------- #
class FocalLoss(nn.Module):
    """Weighted cross-entropy down-weighted for easy examples (same as the text trainer)."""

    def __init__(self, gamma: float = 1.0, weight: torch.Tensor | None = None,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        ce = F.cross_entropy(
            logits, target, weight=self.weight,
            label_smoothing=self.label_smoothing, reduction="none",
        )
        return ((1.0 - pt).pow(self.gamma) * ce).mean()


def class_weights_from_labels(labels, mode: str = "sqrt") -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=len(EMOTIONS)).astype(float)
    counts = np.maximum(counts, 1.0)
    if mode == "none":
        weights = np.ones_like(counts)
    elif mode == "inv":
        weights = counts.sum() / (len(counts) * counts)
    else:
        weights = np.sqrt(counts.sum() / (len(counts) * counts))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float)


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, cfg: dict) -> dict:
    calibrated_logits = calibrate_logits(logits.float(), cfg)
    probs = torch.softmax(calibrated_logits, dim=-1).numpy()
    metrics = evaluate_probs(probs, labels.numpy())
    metrics.pop("predictions", None)
    metrics["calibration"] = {
        "temperature": float(cfg.get("temperature", 1.0) or 1.0),
        "prior_strength": float(cfg.get("prior_strength", 0.0) or 0.0),
    }
    return metrics


# --------------------------------------------------------------------------- #
# Optimisation helpers
# --------------------------------------------------------------------------- #
def build_audio_optimizer(model: AudioEmotionModel, lr: float, head_lr_mult: float,
                          weight_decay: float, layer_decay: float) -> torch.optim.AdamW:
    """Head with a higher LR; encoder layers decayed from top to bottom.

    The convolutional feature extractor is skipped when it is frozen.
    """
    n_layers = int(model.encoder.config.num_hidden_layers)
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def add(param: nn.Parameter, param_lr: float) -> None:
        decay = 0.0 if param.ndim <= 1 else weight_decay
        groups.setdefault((round(param_lr, 10), decay), []).append(param)

    head_modules = [model.proj, model.classifier]
    if hasattr(model, "attention_pool"):
        head_modules.append(model.attention_pool)
    for module in head_modules:
        for param in module.parameters():
            add(param, lr * head_lr_mult)

    for name, param in model.encoder.named_parameters():
        if not param.requires_grad:
            continue
        if ".layers." in name:
            layer = int(name.split(".layers.")[1].split(".")[0]) + 1
        elif name.startswith("layers."):
            layer = int(name.split(".")[1]) + 1
        else:  # feature projection / positional convolution
            layer = 0
        add(param, lr * (layer_decay ** (n_layers - layer)))

    return torch.optim.AdamW(
        [{"params": params, "lr": param_lr, "weight_decay": decay}
         for (param_lr, decay), params in groups.items()]
    )


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    logits, labels = [], []
    for batch in loader:
        batch = dict(batch)
        y = batch.pop("labels")
        batch = {key: value.to(device) for key, value in batch.items()}
        out = model(**batch)
        logits.append(out["logits"].float().cpu())
        labels.append(y.cpu())
    if not logits:
        return torch.zeros((0, len(EMOTIONS))), torch.zeros((0,), dtype=torch.long)
    return torch.cat(logits), torch.cat(labels)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor,
                    max_iter: int = 100) -> float:
    """Temperature scaling: fit a single scalar on dev logits (Guo et al., 2017)."""
    if len(labels) == 0:
        return 1.0
    temperature = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=max_iter,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature.clamp(min=0.05), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.detach().clamp(0.05, 10.0).item())


def tune_prior_strength(logits: torch.Tensor, labels: torch.Tensor, prior,
                        temperature: float) -> float:
    """Pick the prior-correction strength that maximises dev macro-F1."""
    if len(labels) == 0 or prior is None:
        return 0.0
    from sklearn.metrics import f1_score

    y = labels.numpy()
    best_strength, best_score = 0.0, -1.0
    for strength in np.linspace(0.0, 1.0, 11):
        cfg = {"temperature": temperature, "class_prior": prior,
               "prior_strength": float(strength)}
        pred = calibrate_logits(logits, cfg).argmax(-1).numpy()
        score = f1_score(y, pred, average="macro", zero_division=0)
        if score > best_score:
            best_strength, best_score = float(strength), score
    return best_strength


# --------------------------------------------------------------------------- #
# Data / CLI
# --------------------------------------------------------------------------- #
def load_datasets(args):
    if args.dataset == "meld":
        data = {
            split: load_meld_audio(args.data_root, split)
            for split in ("train", "dev", "test")
        }
    else:
        if not args.train_csv or not args.dev_csv:
            raise SystemExit("--dataset manifest requires --train-csv and --dev-csv")
        label_map = None
        if args.label_map:
            label_map = {str(key).strip().lower(): value for key, value in
                         json.loads(Path(args.label_map).read_text()).items()}
        kwargs = dict(
            audio_col=args.audio_col,
            label_col=args.label_col,
            text_col=args.text_col,
            context_col=args.context_col,
            audio_root=args.audio_root,
            label_map=label_map,
        )
        data = {
            "train": load_audio_manifest(args.train_csv, **kwargs),
            "dev": load_audio_manifest(args.dev_csv, **kwargs),
        }
        data["test"] = (load_audio_manifest(args.test_csv, **kwargs)
                        if args.test_csv else data["dev"])

    for split, limit in (("train", args.limit_train), ("dev", args.limit_dev),
                         ("test", args.limit_test)):
        if limit and split in data:
            data[split] = data[split][:limit]
    return data


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("meld", "manifest"), default="meld")
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "datasets" / "MELD.Raw"))
    ap.add_argument("--train-csv")
    ap.add_argument("--dev-csv")
    ap.add_argument("--test-csv")
    ap.add_argument("--audio-col", default="audio")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--text-col", default=None,
                    help="optional transcript column in a manifest (kept for fusion)")
    ap.add_argument("--context-col", default=None,
                    help="optional previous-turns column in a manifest (kept for fusion)")
    ap.add_argument("--audio-root", help="base directory for relative manifest paths")
    ap.add_argument("--label-map", help="JSON mapping raw labels -> MELD emotions")

    ap.add_argument("--output", default=str(PROJECT_ROOT / "experiments" / "audio"))
    ap.add_argument("--model", default=DEFAULT_AUDIO_CONFIG["model_name"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--layer-decay", type=float, default=0.95)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--pooling", choices=("mean", "attention", "max"), default="mean")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--proj-dim", type=int, default=256)
    ap.add_argument("--freeze-feature-extractor", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--focal-gamma", type=float, default=1.0,
                    help="0 = plain cross-entropy")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--class-weighting", choices=("sqrt", "inv", "none"), default="sqrt")
    ap.add_argument("--balanced-sampler", action="store_true",
                    help="sample batches proportional to inverse class frequency")
    ap.add_argument("--augment", action="store_true",
                    help="light gain/noise augmentation for the training split")
    ap.add_argument("--cache-dir",
                    help="cache decoded 16 kHz waveforms here (recommended for MELD)")
    ap.add_argument("--select-metric", choices=("macro_f1", "weighted_f1"),
                    default="macro_f1")
    ap.add_argument("--patience", type=int, default=2,
                    help="stop after N epochs without dev improvement (0 = disable)")
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-dev", type=int)
    ap.add_argument("--limit-test", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None, help="cpu / cuda / auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--num-workers", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    use_amp = bool(args.amp and device.startswith("cuda"))
    print(f"device={device}  amp={use_amp}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "best.pt"

    data = load_datasets(args)
    stats = {split: dataset_stats(samples) for split, samples in data.items()}
    for split, summary in stats.items():
        print(f"{split}: {summary['samples']} samples, labels={summary['label_counts']}")

    cfg = {
        **DEFAULT_AUDIO_CONFIG,
        "model_name": args.model,
        "num_labels": len(EMOTIONS),
        "labels": list(EMOTIONS),
        "proj_dim": args.proj_dim,
        "dropout": args.dropout,
        "pooling": args.pooling,
        "max_seconds": args.max_seconds,
        "sample_rate": SAMPLE_RATE,
        "freeze_feature_extractor": args.freeze_feature_extractor,
        "temperature": 1.0,
        "class_prior": None,
        "prior_strength": 0.0,
    }

    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg["model_name"])
    collate = make_audio_collate(feature_extractor, SAMPLE_RATE)
    cache_root = Path(args.cache_dir) if args.cache_dir else None
    datasets = {
        split: AudioEmotionDataset(
            samples,
            sample_rate=SAMPLE_RATE,
            max_seconds=cfg["max_seconds"],
            cache_dir=str(cache_root / split) if cache_root else None,
            augment=bool(args.augment and split == "train"),
        )
        for split, samples in data.items()
    }

    train_labels = datasets["train"].labels
    sampler = None
    if args.balanced_sampler:
        counts = np.bincount(train_labels, minlength=len(EMOTIONS)).astype(float)
        sample_weights = 1.0 / np.maximum(counts, 1.0)[np.asarray(train_labels)]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_labels), replacement=True,
        )

    loader_kwargs = dict(
        collate_fn=collate,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )
    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=args.batch_size,
            sampler=sampler, shuffle=sampler is None, **loader_kwargs,
        ),
        "dev": DataLoader(
            datasets["dev"], batch_size=max(8, args.batch_size * 2), **loader_kwargs,
        ),
        "test": DataLoader(
            datasets["test"], batch_size=max(8, args.batch_size * 2), **loader_kwargs,
        ),
    }

    model = AudioEmotionModel(
        cfg["model_name"], cfg["num_labels"], cfg["proj_dim"], cfg["dropout"],
        pooling=cfg["pooling"], freeze_feature_extractor=cfg["freeze_feature_extractor"],
    ).to(device)

    weights = class_weights_from_labels(train_labels, args.class_weighting).to(device)
    print("class weights:", {emotion: round(float(weight), 3)
                             for emotion, weight in zip(EMOTIONS, weights)})
    loss_fn = FocalLoss(args.focal_gamma, weight=weights,
                        label_smoothing=args.label_smoothing)

    optimizer = build_audio_optimizer(
        model, args.lr, args.head_lr_mult, args.weight_decay, args.layer_decay
    )
    steps_per_epoch = math.ceil(len(loaders["train"]) / max(1, args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(args.warmup * total_steps), total_steps
    )
    scaler = _make_scaler(use_amp)
    autocast = (torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_amp else nullcontext())

    best_score, best_epoch, bad_epochs = -1.0, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(loaders["train"], desc=f"epoch {epoch}/{args.epochs}")

        for step, batch in enumerate(progress):
            batch = dict(batch)
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}

            with autocast:
                logits = model(**inputs)["logits"]
                loss = loss_fn(logits.float(), labels) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.detach()) * args.grad_accum

            should_step = ((step + 1) % args.grad_accum == 0
                           or step + 1 == len(loaders["train"]))
            if should_step:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            progress.set_postfix(loss=f"{running_loss / (step + 1):.4f}")

        dev_logits, dev_labels = collect_logits(model, loaders["dev"], device)
        dev_metrics = compute_metrics(dev_logits, dev_labels, cfg)
        score = dev_metrics[args.select_metric]
        history.append({
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(loaders["train"])), 4),
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_weighted_f1": dev_metrics["weighted_f1"],
            "dev_accuracy": dev_metrics["accuracy"],
        })
        print(history[-1])

        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            save_audio_checkpoint(model, cfg, checkpoint_path)
            print(f"  saved best checkpoint ({args.select_metric}={score:.4f})")
        else:
            bad_epochs += 1
            if args.patience and bad_epochs >= args.patience:
                print(f"early stopping after {epoch} epochs (best epoch {best_epoch})")
                break

    # ------------------------------------------------------------------ #
    # Calibrate on dev, then evaluate the untouched test split.
    # ------------------------------------------------------------------ #
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)["state_dict"]
    model.load_state_dict(state)
    model.to(device).eval()

    calibration = {"temperature": 1.0, "prior_strength": 0.0, "class_prior": None}
    if args.calibrate:
        dev_logits, dev_labels = collect_logits(model, loaders["dev"], device)
        temperature = fit_temperature(dev_logits, dev_labels)
        counts = np.bincount(train_labels, minlength=len(EMOTIONS)).astype(float)
        prior = ((counts + 1.0) / (counts.sum() + len(EMOTIONS))).tolist()
        strength = tune_prior_strength(dev_logits, dev_labels, prior, temperature)
        calibration = {"temperature": temperature, "prior_strength": strength,
                       "class_prior": prior}
        cfg.update(calibration)
        save_audio_checkpoint(model, cfg, checkpoint_path)
        print("calibration:", {"temperature": round(temperature, 4),
                               "prior_strength": strength})

    dev_metrics = compute_metrics(*collect_logits(model, loaders["dev"], device), cfg=cfg)
    test_logits, test_labels = collect_logits(model, loaders["test"], device)
    uncalibrated_cfg = {**cfg, "temperature": 1.0, "prior_strength": 0.0}
    test_uncalibrated = compute_metrics(test_logits, test_labels, uncalibrated_cfg)
    test_metrics = compute_metrics(test_logits, test_labels, cfg)

    pred = torch.softmax(calibrate_logits(test_logits, cfg), dim=-1).argmax(-1).numpy()
    from sklearn.metrics import classification_report
    print(f"\nTest macro-F1: {test_metrics['macro_f1']:.4f}   "
          f"weighted-F1: {test_metrics['weighted_f1']:.4f}   "
          f"accuracy: {test_metrics['accuracy']:.4f}   ECE: {test_metrics['ece']:.4f}")
    print(classification_report(
        test_labels.numpy(), pred, labels=list(range(len(EMOTIONS))),
        target_names=EMOTIONS, digits=3, zero_division=0,
    ))

    metrics = {
        "config": cfg,
        "data": stats,
        "history": history,
        "best_epoch": best_epoch,
        "dev": dev_metrics,
        "test": test_metrics,
        "test_uncalibrated": test_uncalibrated,
        "calibration": calibration,
        "environment": {"device": device, "amp": use_amp, "seed": args.seed},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {checkpoint_path} and {out_dir / 'metrics.json'}")
    return metrics


if __name__ == "__main__":
    main()
