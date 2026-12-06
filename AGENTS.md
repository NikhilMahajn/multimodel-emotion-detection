# AGENTS.md

Research prototype that predicts seven emotions from text, voice and images, with mental-health
screening signals layered on top. It is **not** a diagnostic/clinical system. Backend is FastAPI;
`frontend/` is an empty placeholder.

## Ground rules

- Run every Python command from the repo root. Imports are `backend.*` and the training scripts
  resolve the project root themselves; `cd backend` breaks imports.
- The canonical label space is `EMOTIONS` in `backend/models/text_model.py`:
  `neutral, joy, sadness, anger, surprise, fear, disgust`. Reuse this object/order for every new
  modality; audio already imports it. Do not redefine the order.
- `README.md` is the single canonical README (the duplicate `README2.md` was merged into it and
  removed). Update `README.md` for documentation changes.
- There is no CI, linter, formatter, or typecheck config. The test suite is the only automated gate.

## Commands

```bash
# runtime + test deps (requirements-dev includes requirements.txt)
pip install -r backend/requirements-dev.txt

# full suite: 86 tests, ~10s, no model download (API tests use fake predictors)
python -m pytest backend/tests -q

# one test
python -m pytest backend/tests/test_mental_health.py::test_negated_statement_does_not_score -q

# API (from repo root)
uvicorn backend.main:app --reload
```

- Voice decoding and some audio tests require the system `ffmpeg` binary (`sudo apt install ffmpeg`).
  Tests that need it are skipped automatically when it is absent.
- Text training/evaluation: `python backend/training/train_text.py ...`,
  `python backend/training/evaluate_pretrained.py ...`.
- Voice training/evaluation: `python backend/training/train_audio.py ...`,
  `python backend/training/evaluate_audio.py ...`.
- Image training/evaluation: `python backend/training/train_image.py ...`,
  `python backend/training/evaluate_image.py ...`.
- Trainers support `--limit-train/--limit-dev/--limit-test` for smoke runs. Text dataset choices are
  `meld|csv`; voice and image choices are `meld|manifest`.
- `backend/training/text_training.ipynb` is a demo. `train_text.py` is the canonical trainer.

## Wiring and data

- `backend/main.py` registers routers. New modality routes must be added there.
- `backend/services/*_service.py` lazily loads and caches one predictor with `lru_cache`. If
  `experiments/<modality>/best.pt` exists it is used; otherwise a pretrained Hugging Face fallback
  downloads on first request (restart the API after changing env vars/model path).
- `build_prediction()` in `text_model.py` is the shared response builder. Modality routes keep the
  same core keys (`label`, `confidence`, `probabilities`, `top_k`, `sentiment`, `uncertainty`,
  `is_uncertain`, `calibrated`), then add a modality block, `distress_index`, `model`, and disclaimer.
- MELD text CSVs are inconsistent: `train/train_sent_emo.csv` is nested, but
  `dev_sent_emo.csv`/`test_sent_emo.csv` are top-level. The loaders handle this; don't "fix" paths.
- MELD media clips live in `train/train_splits`, `dev/dev_splits_complete`,
  `test/output_repeated_splits_test`. Voice and image loaders share these layouts; missing clips are
  skipped with warnings.
- `datasets/MELD.Raw` is gitignored (~11 GB) and is not in a fresh clone. Checkpoints (`*.pt`) and
  most experiment outputs are also ignored. Currently `experiments/` contains only
  `text/pretrained_baseline_test.json`; no `best.pt` is committed.
- Untracked files in `backend/tests/` (`BHA.mp4`, `P.mp4`, `test2.mp4`, `voice-test.mp4`,
  `happy_01.mp3`) are local test media; do not delete or assume they are part of the suite.

## Image modality

The image pipeline follows the audio template and is wired end-to-end:

- `backend/models/image_model.py`: ViT encoder + 256-d projection, Pillow decoding, ffmpeg frame
  extraction, calibration, and a pretrained facial-expression fallback
  (`dima806/facial_emotions_image_detection`).
- `backend/services/image_data.py`: manifest loader, `ImageEmotionDataset`, frame cache, batching,
  light augmentation.
- `backend/services/meld_image_data.py`: maps MELD CSV rows to the existing `.mp4` clips.
- `backend/services/image_service.py` + `backend/api/image_routes.py`: cached predictor, `/image`
  routes, env overrides (`IMAGE_MODEL_PATH`, `IMAGE_PRETRAINED_MODEL`, `IMAGE_DEVICE`,
  `IMAGE_TEMPERATURE`).
- `backend/training/train_image.py` / `evaluate_image.py`: same calibration/metrics flow as audio.

MELD frames are extracted at `--frame-position` (default 0.5 s) and cached under `--cache-dir`;
use that for training/evaluation. `POST /image/predict` is intentionally image-only; the model and
scripts also accept video paths. Map pretrained labels into `EMOTIONS` by summing duplicate targets
then renormalising (as audio does). Return the 256-d projection as the fusion embedding for
fine-tuned checkpoints.

## Mental-health review checks

- `backend/services/mental_health.py` is the only risk layer: transparent, English-only, rule-based,
  and called from `/text/predict` only. Voice and image return `distress_index` but perform no
  clinical risk assessment. Do not present image/voice emotion as risk or diagnosis.
- Preserve disclaimers and crisis resources. New modalities should reuse `DISCLAIMER` and
  `distress_index()` rather than inventing clinical scores.
- Judge models on macro-F1, per-class recall (especially sadness/fear/disgust), and ECE — not
  accuracy. MELD is ~47% neutral and is acted TV dialogue, not clinical data.
- Calibration (temperature scaling + optional class-prior correction) is fitted on dev and stored in
  the checkpoint. Keep text/voice confidence semantics aligned when adding fusion.
