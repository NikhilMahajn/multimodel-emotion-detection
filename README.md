# Multimodal Emotion Detection for Mental Health

A research prototype that predicts seven emotions (`neutral`, `joy`, `sadness`, `anger`,
`surprise`, `fear`, `disgust`) from text, voice and images. The label space and inference interfaces
are shared across modalities so a fusion model can be added next.

## Modalities

| Modality | Status | Endpoint | Default model |
|---|---|---|---|
| Text | implemented | `POST /text/predict` | fine-tuned RoBERTa (`experiments/text/best.pt`) or Hugging Face fallback |
| Voice | implemented | `POST /audio/predict` | fine-tuned Wav2Vec2 (`experiments/audio/best.pt`) or Hugging Face fallback |
| Image | implemented | `POST /image/predict` | fine-tuned ViT (`experiments/image/best.pt`) or facial-expression fallback |
| Fusion | planned | — | late fusion over calibrated probabilities / embeddings |

## Text pipeline

| Piece | Location |
|---|---|
| Model, encoding, calibration, inference | `backend/models/text_model.py` |
| MELD text loading (context + speaker) | `backend/services/meld_text_data.py` |
| Generic mental-health CSV loading | `backend/services/text_data.py` |
| Mental-health safety signals | `backend/services/mental_health.py` |
| Training (canonical) | `backend/training/train_text.py` |
| Notebook demo | `backend/training/text_training.ipynb` |
| Evaluation | `backend/training/evaluate_pretrained.py` |
| Word-level explanations | `backend/explainability/text_explainer.py` |
| API | `backend/api/text_routes.py` (`POST /text/predict`, `GET /text/model-info`) |
| Tests | `backend/tests/` |

### What changed and why

The original model was a RoBERTa classifier trained on MELD with weighted-F1 selection. The
improvements target the failure modes that matter when the output is used around mental health:

- **Macro-F1 selection and reporting.** MELD is ~47% `neutral`; weighted-F1 hides poor recall on
  `sadness`, `fear` and `disgust`. Training now selects on macro-F1 and reports per-class
  precision/recall, confusion matrices and ECE.
- **Focal loss + square-root-damped class weights + label smoothing** (`train_text.py`), so minority
  emotions get gradient without the model collapsing into them.
- **Recent-context encoding.** Long dialogue contexts now keep their most recent turns rather than
  losing them to right-side tokenizer truncation; the current utterance is always preserved.
- **Pooling options** (`--pooling cls|mean|attention`) for longer, less structured messages.
- **Calibration on dev** (temperature scaling + optional class-prior correction). Calibrated
  probabilities make the API's confidence and uncertainty flag more meaningful.
- **Richer inference output**: top-k emotions, entropy/uncertainty, derived sentiment and the
  256-d fusion embedding, while keeping the original `label`/`confidence`/`probabilities` keys.
- **Domain adaptation**: `--dataset csv` trains on any labelled mental-health text corpus, with
  configurable columns and a label-mapping JSON (`happy`→`joy`, `anxious`→`fear`, ...).
- **Safety layer**: transparent rule-based screening for suicidal ideation, self-harm,
  hopelessness, worthlessness, isolation, acute distress and substance use. It handles negation,
  third-person attribution, historical mentions, screening questions and safe mentions ("suicide
  prevention"), and adds a distress summary and conversation trend.
- **Bug fix**: MELD ships `train/train_sent_emo.csv` but puts `dev_sent_emo.csv` and
  `test_sent_emo.csv` at the top level; the old loader assumed the nested layout for all splits and
  crashed on dev/test.

### Run the API

```bash
pip install -r backend/requirements.txt
# uses experiments/text/best.pt if present, otherwise the pretrained HF fallback
uvicorn backend.main:app --reload
```

```bash
curl -X POST localhost:8000/text/predict -H "Content-Type: application/json" -d '{
  "text": "I feel like a burden and I do not see the point anymore.",
  "context": ["Work has been impossible lately.", "I barely sleep."],
  "explain": true,
  "analyze_context": true
}'
```

The response keeps `label`, `confidence` and `probabilities`, and adds:

- `top_k`, `sentiment`, `uncertainty` / `is_uncertain`, `calibrated`
- `risk`: `level` (`none`/`low`/`moderate`/`high`), `score`, `urgent`, matched `signals` with flags,
  a recommendation, crisis resources and a disclaimer
- `distress_index`: heuristic summary of sadness/fear/anger/disgust
- `context_trend` (when `analyze_context=true`): negative-affect trend over the supplied turns
- `explanation` (when `explain=true`): per-word occlusion importances
- `model` and `disclaimer`

`GET /text/model-info` reports the active backend, labels, device and calibration.

Environment overrides: `TEXT_MODEL_PATH`, `TEXT_PRETRAINED_MODEL`, `TEXT_DEVICE`,
`TEXT_TEMPERATURE` and `TEXT_MAX_LENGTH`. A fine-tuned checkpoint uses its training token limit
(128 by default); the pretrained fallback defaults to 256 tokens. Longer messages are truncated
from the right, so train with a larger `--max-length` for long journal-style text.

### Train

MELD layout: `datasets/MELD.Raw/train/train_sent_emo.csv`,
`datasets/MELD.Raw/dev_sent_emo.csv`, `datasets/MELD.Raw/test_sent_emo.csv`.

```bash
# GPU strongly recommended; CPU works but is slow
python backend/training/train_text.py --dataset meld --epochs 5 --batch-size 16
```

Outputs `experiments/text/best.pt` and `experiments/text/metrics.json`. Useful flags:
`--focal-gamma`, `--class-weighting sqrt|inv|none`, `--pooling`, `--context-turns`,
`--layer-decay`, `--select-metric`, `--patience`, `--no-calibrate`, `--limit-train` (smoke tests).

Adapt to a counselling/support-forum CSV:

```bash
python backend/training/train_text.py --dataset csv \
  --train-csv data/train.csv --dev-csv data/dev.csv --test-csv data/test.csv \
  --text-col message --label-col emotion --context-col previous_turns \
  --label-map data/label_map.json --output experiments/text-mh
```

Columns default to `text` and `label`. A context column can contain a JSON list or
`"turn A || turn B"`; alternatively pass `--dialogue-col` and `--utterance-col` to build context
from previous rows. `--label-map` is a JSON object mapping raw labels to MELD emotions.

### Evaluate

```bash
python backend/training/evaluate_pretrained.py --checkpoint experiments/text/best.pt
python backend/training/evaluate_pretrained.py --split dev --limit 300 --errors 10
python backend/training/evaluate_pretrained.py            # pretrained fallback baseline
```

Reports macro-F1, weighted-F1, accuracy, top-2 accuracy, ECE, per-class metrics and a confusion
matrix; `--errors N` prints misclassified minority-class examples for error analysis.

Reference run (pretrained fallback, full MELD test, CPU): macro-F1 0.358, weighted-F1 0.516,
ECE 0.161, with sadness recall 0.188 and fear recall 0.160. The report is saved at
`experiments/text/pretrained_baseline_test.json`; use it as the baseline when comparing a
fine-tuned checkpoint.

### Tests

```bash
pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -q
```

## Voice pipeline

| Piece | Location |
|---|---|
| Model, decoding, calibration, inference | `backend/models/audio_model.py` |
| MELD audio loading (ID -> `.mp4` clips) | `backend/services/meld_audio_data.py` |
| Manifest loading, waveform cache, batching, augmentation | `backend/services/audio_data.py` |
| Shared model loader / environment defaults | `backend/services/audio_service.py` |
| Training (canonical) | `backend/training/train_audio.py` |
| Evaluation | `backend/training/evaluate_audio.py` |
| Shared metrics | `backend/training/metrics.py` |
| API | `backend/api/audio_routes.py` (`POST /audio/predict`, `GET /audio/model-info`) |
| Tests | `backend/tests/test_audio_api.py`, `backend/tests/test_audio_model_utils.py` |

### What it does and why

- **Wav2Vec2 voice classifier trained on MELD clips.** A Wav2Vec2/HuBERT encoder is followed by
  mean/attention/max pooling, a 256-d projection and a seven-emotion classifier. The 256-d
  projection is the intended fusion embedding.
- **ffmpeg decoding, no librosa/torchaudio.** Paths and uploaded bytes are converted to 16 kHz mono
  float32 with the system `ffmpeg` binary. MELD `.mp4`, browser `.webm`/`.ogg`, WAV, MP3 and M4A
  all work. Only the first `AUDIO_MAX_SECONDS` seconds are scored (10 by default).
- **No-training fallback.** If `experiments/audio/best.pt` is absent, the API loads
  `Dpngtm/wav2vec2-emotion-recognition` and maps its labels onto the shared seven labels. This lets
  you exercise the endpoint without training anything first.
- **Macro-F1 selection, focal loss and class weights.** MELD is neutral-heavy and acted; selecting
  and reporting macro-F1 keeps sadness/fear/disgust visible.
- **Calibration on dev.** Temperature scaling and optional class-prior correction are stored in the
  checkpoint, so confidence and `is_uncertain` mean the same thing as in the text pipeline.
- **Light augmentation and waveform caching.** Training can add random gain/noise, and
  `--cache-dir` stores decoded 16 kHz waveforms as float16 `.npy` files so MELD is not re-decoded
  with ffmpeg every epoch.
- **MELD audio layout handling.** The loader resolves `train/train_splits`,
  `dev/dev_splits_complete` and `test/output_repeated_splits_test`, and skips missing clips with a
  warning instead of crashing.

### Run the voice API

```bash
# system dependency (required for decoding)
sudo apt install ffmpeg      # Debian/Ubuntu
# macOS: brew install ffmpeg

pip install -r backend/requirements.txt
# uses experiments/audio/best.pt if present, otherwise the pretrained HF fallback
uvicorn backend.main:app --reload
```

```bash
curl -X POST localhost:8000/audio/predict -F "file=@clip.wav"
curl -X POST localhost:8000/audio/predict -F "file=@voice-note.webm"
curl -X POST localhost:8000/audio/predict -F "file=@datasets/MELD.Raw/dev/dev_splits_complete/dia0_utt0.mp4"
```

The response keeps the same core fields as the text endpoint (`label`, `confidence`,
`probabilities`, `top_k`, `sentiment`, `uncertainty`, `is_uncertain`, `calibrated`) and adds:

- `audio`: used `duration_seconds`, `sample_rate`, `max_seconds`, original `filename`,
  `content_type` and upload `bytes`
- `distress_index`: heuristic summary of sadness/fear/anger/disgust from the voice probabilities
- `model` and `disclaimer`

`GET /audio/model-info` reports the active backend, labels, device, sample rate, maximum duration,
embedding dimension, calibration and (for the fallback) the source-to-shared label mapping.

Environment overrides: `AUDIO_MODEL_PATH`, `AUDIO_PRETRAINED_MODEL`, `AUDIO_DEVICE`,
`AUDIO_TEMPERATURE` and `AUDIO_MAX_SECONDS`. The pretrained fallback needs a model download on the
first request; the fine-tuned checkpoint is loaded locally.

Fallback label mapping:

| Model label | Shared label |
|---|---|
| `angry` | `anger` |
| `calm` | `neutral` |
| `disgust` | `disgust` |
| `fearful` | `fear` |
| `happy` | `joy` |
| `sad` | `sadness` |
| `surprised` | `surprise` |

### Train the voice model

MELD audio is expected under `datasets/MELD.Raw` (the `.mp4` clips plus the CSV files).

```bash
# GPU strongly recommended; CPU works but is slow
python backend/training/train_audio.py --dataset meld --epochs 5 --batch-size 8 \
  --cache-dir experiments/audio/cache --num-workers 4
```

Outputs `experiments/audio/best.pt` and `experiments/audio/metrics.json`. Useful flags:
`--model`, `--pooling mean|attention|max`, `--max-seconds`, `--freeze-feature-extractor` /
`--no-freeze-feature-extractor`, `--augment`, `--balanced-sampler`, `--focal-gamma`,
`--class-weighting sqrt|inv|none`, `--select-metric`, `--patience`, `--no-calibrate`,
`--limit-train` / `--limit-dev` / `--limit-test` (smoke tests).

Adapt to a counselling/support voice dataset with a manifest CSV:

```bash
python backend/training/train_audio.py --dataset manifest \
  --train-csv data/train.csv --dev-csv data/dev.csv --test-csv data/test.csv \
  --audio-col path --label-col emotion --audio-root data/audio \
  --output experiments/audio-mh
```

The manifest needs an audio column (default `audio`) and a label column (default `label`). Relative
paths are resolved against the CSV directory or `--audio-root`. Optional `text`/`context` columns
are preserved in the samples for a future fusion model. Labels are normalised through the shared
aliases (`happy` -> `joy`, `anxious` -> `fear`, `calm` -> `neutral`, ...); `--label-map` accepts a
JSON mapping for dataset-specific names.

### Evaluate the voice model

```bash
python backend/training/evaluate_audio.py --checkpoint experiments/audio/best.pt
python backend/training/evaluate_audio.py --split dev --limit 200 --errors 10
python backend/training/evaluate_audio.py            # pretrained fallback baseline
python backend/training/evaluate_audio.py --manifest data/test.csv \
  --audio-col path --label-col emotion --audio-root data/audio
```

Reports macro-F1, weighted-F1, accuracy, top-2 accuracy, ECE, per-class metrics and a confusion
matrix; `--errors N` prints misclassified minority-class clips for error analysis.

### Tests

```bash
pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -q
```

The audio unit tests decode a generated WAV with ffmpeg (skipped automatically if ffmpeg is not
installed) and use fake predictors for the API contract tests, so no model download is needed.

## Image pipeline

| Piece | Location |
|---|---|
| Model, decoding, calibration, inference | `backend/models/image_model.py` |
| MELD video/frame loading (ID -> clip) | `backend/services/meld_image_data.py` |
| Manifest loading, frame cache, batching, augmentation | `backend/services/image_data.py` |
| Shared model loader / environment defaults | `backend/services/image_service.py` |
| Training (canonical) | `backend/training/train_image.py` |
| Evaluation | `backend/training/evaluate_image.py` |
| API | `backend/api/image_routes.py` (`POST /image/predict`, `GET /image/model-info`) |
| Tests | `backend/tests/test_image_*.py` |

### What it does and why

- **ViT image classifier trained on MELD frames.** A ViT/vision-transformer encoder is followed by
  CLS/mean/attention pooling, a 256-d projection and a seven-emotion classifier. The 256-d
  projection is the intended fusion embedding.
- **Still images and video frames.** Uploaded JPEG/PNG/WebP/BMP/GIF is decoded with Pillow. MELD
  stores short `.mp4` clips, so the loader extracts one frame per clip with the system `ffmpeg`
  binary (at `--frame-position`, default 0.5 s) and caches it as JPEG for later epochs.
- **No-training fallback.** If `experiments/image/best.pt` is absent, the API loads
  `dima806/facial_emotions_image_detection` and maps its labels onto the shared seven labels. This
  lets you exercise the endpoint without training anything first.
- **Macro-F1 selection, focal loss and class weights.** MELD is neutral-heavy and acted; selecting
  and reporting macro-F1 keeps sadness/fear/disgust visible.
- **Calibration on dev.** Temperature scaling and optional class-prior correction are stored in the
  checkpoint, so confidence and `is_uncertain` mean the same thing as in the other pipelines.
- **Light augmentation and frame caching.** Training can add mirroring/brightness/contrast/colour
  jitter, and `--cache-dir` stores extracted frames as JPEG so MELD is not re-decoded with ffmpeg
  every epoch.
- **MELD video layout handling.** The loader resolves `train/train_splits`,
  `dev/dev_splits_complete` and `test/output_repeated_splits_test`, and skips missing clips with a
  warning instead of crashing.

### Run the image API

```bash
# system dependency (required for MELD video-frame extraction)
sudo apt install ffmpeg      # Debian/Ubuntu
# macOS: brew install ffmpeg

pip install -r backend/requirements.txt
# uses experiments/image/best.pt if present, otherwise the pretrained HF fallback
uvicorn backend.main:app --reload
```

```bash
curl -X POST localhost:8000/image/predict -F "file=@face.jpg"
curl -X POST localhost:8000/image/predict -F "file=@screenshot.png"
```

The response keeps the same core fields as the other endpoints (`label`, `confidence`,
`probabilities`, `top_k`, `sentiment`, `uncertainty`, `is_uncertain`, `calibrated`) and adds:

- `image`: used `width`, `height`, `mode`, original `filename`, `content_type` and upload `bytes`
- `distress_index`: heuristic summary of sadness/fear/anger/disgust from the image probabilities
- `model` and `disclaimer`

`GET /image/model-info` reports the active backend, labels, device, image size, embedding dimension,
calibration and (for the fallback) the source-to-shared label mapping.

Environment overrides: `IMAGE_MODEL_PATH`, `IMAGE_PRETRAINED_MODEL`, `IMAGE_DEVICE` and
`IMAGE_TEMPERATURE`. The pretrained fallback needs a model download on the first request; the
fine-tuned checkpoint is loaded locally.

Fallback label mapping:

| Model label | Shared label |
|---|---|
| `angry` | `anger` |
| `disgust` | `disgust` |
| `fear` | `fear` |
| `happy` | `joy` |
| `neutral` | `neutral` |
| `sad` | `sadness` |
| `surprise` | `surprise` |

### Train the image model

MELD video clips are expected under `datasets/MELD.Raw` (the `.mp4` clips plus the CSV files).

```bash
# GPU strongly recommended; CPU works but is slow
python backend/training/train_image.py --dataset meld --epochs 5 --batch-size 16 \
  --cache-dir experiments/image/frames --num-workers 4
```

Outputs `experiments/image/best.pt` and `experiments/image/metrics.json`. Useful flags:
`--model`, `--pooling cls|mean|attention`, `--frame-position`, `--augment`, `--balanced-sampler`,
`--focal-gamma`, `--class-weighting sqrt|inv|none`, `--select-metric`, `--patience`,
`--no-calibrate`, `--limit-train` / `--limit-dev` / `--limit-test` (smoke tests).

Adapt to a counselling/support image dataset with a manifest CSV:

```bash
python backend/training/train_image.py --dataset manifest \
  --train-csv data/train.csv --dev-csv data/dev.csv --test-csv data/test.csv \
  --image-col path --label-col emotion --image-root data/frames \
  --output experiments/image-mh
```

The manifest needs an image/video column (default `image`) and a label column (default `label`).
Relative paths are resolved against the CSV directory or `--image-root`. Optional `text`/`context`
columns are preserved in the samples for a future fusion model. Labels are normalised through the
shared aliases (`happy` -> `joy`, `anxious` -> `fear`, `calm` -> `neutral`, ...); `--label-map`
accepts a JSON mapping for dataset-specific names.

### Evaluate the image model

```bash
python backend/training/evaluate_image.py --checkpoint experiments/image/best.pt
python backend/training/evaluate_image.py --split dev --limit 300 --errors 10
python backend/training/evaluate_image.py            # pretrained fallback baseline
python backend/training/evaluate_image.py --manifest data/test.csv \
  --image-col path --label-col emotion --image-root data/frames
```

Reports macro-F1, weighted-F1, accuracy, top-2 accuracy, ECE, per-class metrics and a confusion
matrix; `--errors N` prints misclassified minority-class images for error analysis.

### Tests

```bash
pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -q
```

The image unit tests generate their own images, extract a tiny video frame with ffmpeg when it is
available, and use fake predictors for the API contract tests, so no model download is needed.

## Fusion roadmap

All modality models share the label order `EMOTIONS` from `backend/models/text_model.py`. Use
`predict_proba(..., return_embedding=True)` when you need feature vectors:

| Modality | Fine-tuned embedding | Pretrained fallback embedding |
|---|---|---|
| Text | 256-d projection | 768-d encoder state |
| Voice | 256-d projection | 768-d pooled encoder state |
| Image | 256-d projection | 768-d pooled encoder state |

Check `GET /text/model-info`, `GET /audio/model-info` and `GET /image/model-info` before wiring
fusion; the dimension and backend differ between checkpoint and fallback. The recommended
progression is:

1. **Late fusion of calibrated probabilities.** Average the seven-class probability vectors with
   per-modality weights tuned on the dev split. This is robust when one modality is missing or
   noisy, and it does not require retraining the modality models.
2. **Confidence-aware fusion.** Down-weight a modality when `uncertainty.normalized_entropy` is high
   or the clip is too short/silent.
3. **Feature fusion.** Concatenate the 256-d embeddings (text + voice + image) and train a small
   MLP or logistic-regression head on dev/train data. Keep late fusion as a baseline.

Example late fusion:

```python
import numpy as np
from backend.models.text_model import EMOTIONS

text_probs = np.array([...])   # 7 values from /text/predict
voice_probs = np.array([...])  # 7 values from /audio/predict
image_probs = np.array([...])  # 7 values from /image/predict
fused = 0.5 * text_probs + 0.3 * voice_probs + 0.2 * image_probs
fused = fused / fused.sum()
emotion = EMOTIONS[int(fused.argmax())]
```

Do not average raw logits across models with different calibration, and evaluate fusion on held-out
data with per-class recall and ECE, not just accuracy. A future `POST /fusion/predict` can accept
text + audio + image together, or call the existing modality endpoints and combine their responses;
keep the response shape shared so the frontend does not need modality-specific handling.

## Caveat

MELD is scripted TV dialogue (*Friends*), not clinical data. The pretrained voice fallback was
trained on acted English speech corpora (RAVDESS/CREMA-D/SAVEE/TESS style), so microphone quality,
accent, speaking style, background noise and domain shift all affect it. The pretrained image
fallback was trained on posed facial-expression images, so lighting, camera angle, occlusion,
culture and domain shift all affect it. Voice and image emotion are not measurements of a person's
mental state, and those endpoints perform no clinical risk assessment on their own. Predicted
emotions and text risk signals are not a diagnosis or a clinical risk assessment. The text safety
layer is an English-only lexicon with known false positives/negatives; it must be reviewed and
validated by qualified clinicians, and deployed with a human escalation protocol, before any
mental-health use. Validate every modality and the fusion model on data from your target population
and monitor per-class recall rather than accuracy.
