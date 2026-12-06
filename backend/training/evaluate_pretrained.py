"""Evaluate a text emotion model on MELD (no training involved).

Works with either the fine-tuned checkpoint produced by ``train_text.py`` or the pretrained
Hugging Face fallback.  Reports macro-F1 as well as weighted-F1: macro-F1 treats sadness, fear and
disgust as equally important to neutral, which is the relevant view for mental-health screening.

Examples::

    python backend/training/evaluate_pretrained.py                      # pretrained, MELD test
    python backend/training/evaluate_pretrained.py --checkpoint experiments/text/best.pt
    python backend/training/evaluate_pretrained.py --split dev --limit 300 --errors 10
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

from backend.models.text_model import (EMOTIONS, PRETRAINED_DEFAULT,
                                       PretrainedTextPredictor, TextEmotionPredictor)
from backend.services.meld_text_data import load_meld_text
from backend.training.metrics import evaluate_probs, expected_calibration_error, print_evaluation


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=("train", "dev", "test"))
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "datasets" / "MELD.Raw"))
    ap.add_argument("--checkpoint", help="fine-tuned checkpoint (defaults to pretrained HF model)")
    ap.add_argument("--model", default=PRETRAINED_DEFAULT,
                    help="Hugging Face model used when --checkpoint is not given")
    ap.add_argument("--limit", type=int, default=None, help="only evaluate the first N utterances")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--report", help="write the full metrics JSON here")
    ap.add_argument("--errors", type=int, default=0,
                    help="print N misclassified examples (focus on sadness/fear/anger)")
    args = ap.parse_args(argv)

    samples = load_meld_text(args.data_root, args.split, include_speaker=True)
    if args.limit:
        samples = samples[: args.limit]

    if args.checkpoint:
        predictor = TextEmotionPredictor(args.checkpoint, device=args.device)
        # The fine-tuned model was trained with speaker-prefixed text and dialogue context.
        items = [(s["text"], s["context"]) for s in samples]
        display_texts = [s["text"] for s in samples]
    else:
        predictor = PretrainedTextPredictor(args.model, device=args.device)
        # The pretrained model was trained on single utterances; drop the speaker prefix/context.
        display_texts = [s["text"].split(": ", 1)[-1] for s in samples]
        items = [(t, None) for t in display_texts]

    labels = np.asarray([s["label"] for s in samples], dtype=int)
    probs = []
    for i in tqdm(range(0, len(items), args.batch_size), desc="predicting"):
        probs.append(predictor.predict_proba(items[i:i + args.batch_size]))
    probs = np.concatenate(probs, axis=0) if probs else np.zeros((0, len(EMOTIONS)))

    metrics = evaluate_probs(probs, labels)
    pred = np.asarray(metrics["predictions"])
    print(f"\n{args.split}  samples={len(samples)}  "
          f"macro-F1={metrics['macro_f1']:.4f}  weighted-F1={metrics['weighted_f1']:.4f}  "
          f"accuracy={metrics['accuracy']:.4f}  ECE={metrics['ece']:.4f}")
    print_evaluation(labels, metrics)
    metrics.pop("predictions")

    if args.errors:
        # Error analysis matters most for the minority, mental-health-relevant classes.
        focus = {"sadness", "fear", "anger", "disgust"}
        shown = 0
        for text, gold, guess, confidence in zip(
            display_texts, labels, pred, probs.max(axis=1)
        ):
            if gold != guess and EMOTIONS[gold] in focus:
                print(f"\n[gold={EMOTIONS[gold]}  pred={EMOTIONS[guess]}  p={confidence:.2f}] {text}")
                shown += 1
                if shown >= args.errors:
                    break
        if shown == 0:
            print("\nNo misclassified minority-class examples to show.")

    report = {
        "split": args.split,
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
