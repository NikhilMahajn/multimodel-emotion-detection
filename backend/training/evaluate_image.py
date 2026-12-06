"""Evaluate an image emotion model on MELD video frames or an image manifest.

Works with a fine-tuned checkpoint from ``train_image.py`` or the pretrained Hugging Face fallback.
Macro-F1 is reported next to weighted-F1 because sadness/fear/disgust recall matters more than
neutral-heavy accuracy for mental-health screening.

Examples::

    python backend/training/evaluate_image.py --checkpoint experiments/image/best.pt
    python backend/training/evaluate_image.py --split dev --limit 300 --errors 10
    python backend/training/evaluate_image.py            # pretrained fallback baseline
    python backend/training/evaluate_image.py --manifest data/test.csv \\
        --image-col path --label-col emotion --image-root data/frames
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

from backend.models.image_model import (PRETRAINED_IMAGE_DEFAULT, ImageEmotionPredictor,
                                        PretrainedImagePredictor)
from backend.models.text_model import EMOTIONS
from backend.services.image_data import ImageEmotionDataset, load_image_manifest
from backend.services.meld_image_data import load_meld_image
from backend.training.metrics import evaluate_probs, print_evaluation


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=("train", "dev", "test"))
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "datasets" / "MELD.Raw"))
    ap.add_argument("--manifest", help="evaluate a manifest CSV instead of MELD")
    ap.add_argument("--image-col", default="image")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--image-root", help="base directory for relative manifest paths")
    ap.add_argument("--label-map", help="JSON mapping raw labels -> MELD emotions")
    ap.add_argument("--checkpoint", help="fine-tuned checkpoint (defaults to pretrained HF model)")
    ap.add_argument("--model", default=PRETRAINED_IMAGE_DEFAULT,
                    help="Hugging Face model used when --checkpoint is not given")
    ap.add_argument("--limit", type=int, default=None,
                    help="only evaluate the first N images/clips")
    ap.add_argument("--frame-position", type=float, default=0.5,
                    help="seconds into a MELD clip used for the evaluation frame")
    ap.add_argument("--cache-dir", help="cache extracted video frames here")
    ap.add_argument("--batch-size", type=int, default=16)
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
        samples = load_image_manifest(
            args.manifest, image_col=args.image_col, label_col=args.label_col,
            image_root=args.image_root, label_map=label_map,
        )
        split_name = "manifest"
    else:
        samples = load_meld_image(args.data_root, args.split)
        split_name = args.split
    if args.limit:
        samples = samples[: args.limit]

    if args.checkpoint:
        predictor = ImageEmotionPredictor(args.checkpoint, device=args.device)
    else:
        predictor = PretrainedImagePredictor(args.model, device=args.device)

    dataset = ImageEmotionDataset(
        samples, frame_position=args.frame_position, cache_dir=args.cache_dir, augment=False
    )
    labels = np.asarray([sample["label"] for sample in samples], dtype=int)
    probs = []
    for start in tqdm(range(0, len(dataset), args.batch_size), desc="predicting"):
        batch = [dataset[i] for i in range(start, min(start + args.batch_size, len(dataset)))]
        probs.append(predictor.predict_proba([item["image"] for item in batch]))
    probs = np.concatenate(probs, axis=0) if probs else np.zeros((0, len(EMOTIONS)))

    metrics = evaluate_probs(probs, labels)
    pred = np.asarray(metrics["predictions"])
    print(f"\n{split_name}  samples={len(samples)}  "
          f"macro-F1={metrics['macro_f1']:.4f}  weighted-F1={metrics['weighted_f1']:.4f}  "
          f"accuracy={metrics['accuracy']:.4f}  ECE={metrics['ece']:.4f}")
    print_evaluation(labels, metrics)
    metrics.pop("predictions")

    if args.errors:
        focus = {"sadness", "fear", "anger", "disgust"}
        shown = 0
        for sample, gold, guess, confidence in zip(
            samples, labels, pred, probs.max(axis=1)
        ):
            if gold != guess and EMOTIONS[gold] in focus:
                text = sample.get("text", "")
                print(f"\n[gold={EMOTIONS[gold]}  pred={EMOTIONS[guess]}  "
                      f"p={confidence:.2f}] {sample['image']}"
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
