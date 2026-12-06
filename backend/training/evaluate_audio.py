"""Evaluate a voice emotion model on MELD clips or a manifest CSV.

Works with a fine-tuned checkpoint from ``train_audio.py`` or the pretrained Hugging Face fallback.
Macro-F1 is reported next to weighted-F1 because sadness/fear/disgust recall matters more than
neutral-heavy accuracy for mental-health screening.

Examples::

    python backend/training/evaluate_audio.py --checkpoint experiments/audio/best.pt
    python backend/training/evaluate_audio.py --split dev --limit 200 --errors 10
    python backend/training/evaluate_audio.py            # pretrained fallback baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = next(p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
                    if (p / "backend").is_dir())
sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm

from backend.models.audio_model import (PRETRAINED_AUDIO_DEFAULT, AudioEmotionPredictor,
                                        PretrainedAudioPredictor)
from backend.models.text_model import EMOTIONS
from backend.services.audio_data import load_audio_manifest
from backend.services.meld_audio_data import load_meld_audio
from backend.training.metrics import evaluate_probs, print_evaluation


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=("train", "dev", "test"))
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "datasets" / "MELD.Raw"))
    ap.add_argument("--manifest", help="evaluate a manifest CSV instead of MELD")
    ap.add_argument("--audio-col", default="audio")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--audio-root", help="base directory for relative manifest paths")
    ap.add_argument("--label-map", help="JSON mapping raw labels -> MELD emotions")
    ap.add_argument("--checkpoint", help="fine-tuned checkpoint (defaults to pretrained HF model)")
    ap.add_argument("--model", default=PRETRAINED_AUDIO_DEFAULT,
                    help="Hugging Face model used when --checkpoint is not given")
    ap.add_argument("--limit", type=int, default=None,
                    help="only evaluate the first N clips")
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--report", help="write the full metrics JSON here")
    ap.add_argument("--errors", type=int, default=0,
                    help="print N misclassified examples (focus on sadness/fear/anger)")
    args = ap.parse_args(argv)

    if args.manifest:
        label_map = None
        if args.label_map:
            label_map = {str(key).strip().lower(): value for key, value in
                         json.loads(Path(args.label_map).read_text()).items()}
        samples = load_audio_manifest(
            args.manifest, audio_col=args.audio_col, label_col=args.label_col,
            audio_root=args.audio_root, label_map=label_map,
        )
        split_name = "manifest"
    else:
        samples = load_meld_audio(args.data_root, args.split)
        split_name = args.split
    if args.limit:
        samples = samples[: args.limit]

    if args.checkpoint:
        predictor = AudioEmotionPredictor(args.checkpoint, device=args.device)
    else:
        predictor = PretrainedAudioPredictor(
            args.model, device=args.device, max_seconds=args.max_seconds
        )

    labels = np.asarray([sample["label"] for sample in samples], dtype=int)
    items = [sample["audio"] for sample in samples]
    probs = []
    for start in tqdm(range(0, len(items), args.batch_size), desc="predicting"):
        probs.append(predictor.predict_proba(items[start:start + args.batch_size]))
    probs = np.concatenate(probs, axis=0) if probs else np.zeros((0, len(EMOTIONS)))

    metrics = evaluate_probs(probs, labels)
    pred = np.asarray(metrics["predictions"])
    print(f"\n{split_name}  samples={len(samples)}  "
          f"macro-F1={metrics['macro_f1']:.4f}  weighted-F1={metrics['weighted_f1']:.4f}  "
          f"accuracy={metrics['accuracy']:.4f}  ECE={metrics['ece']:.4f}")
    print_evaluation(labels, metrics)
    metrics.pop("predictions")

    if args.errors:
        # Error analysis matters most for the minority, mental-health-relevant classes.
        focus = {"sadness", "fear", "anger", "disgust"}
        shown = 0
        for sample, gold, guess, confidence in zip(
            samples, labels, pred, probs.max(axis=1)
        ):
            if gold != guess and EMOTIONS[gold] in focus:
                text = sample.get("text", "")
                print(f"\n[gold={EMOTIONS[gold]}  pred={EMOTIONS[guess]}  "
                      f"p={confidence:.2f}] {sample['audio']}"
                      + (f"\n  {text}" if text else ""))
                shown += 1
                if shown >= args.errors:
                    break
        if shown == 0:
            print("\nNo misclassified minority-class examples to show.")

    report = {
        "split": split_name,
        "n": len(samples),
        "backend": predictor.info(),
        "metrics": metrics,
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.report}")
    return report


if __name__ == "__main__":
    main()
