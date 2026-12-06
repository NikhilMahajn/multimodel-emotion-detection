"""Voice emotion API: upload a short audio/video clip and get a calibrated emotion prediction.

``POST /audio/predict`` accepts multipart form data (``file``) so browser ``MediaRecorder`` output
(``.webm``/``.ogg``) works directly, as do WAV/MP3/M4A files and MELD ``.mp4`` clips.  Decoding is
handled by ffmpeg at 16 kHz mono; the first ``AUDIO_MAX_SECONDS`` seconds are scored.
"""
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.audio_model import AudioDecodeError
from backend.services.audio_service import get_audio_model_info, get_audio_predictor
from backend.services.mental_health import (DISCLAIMER, distress_index)

router = APIRouter(prefix="/audio", tags=["audio"])

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB; enough for a multi-minute compressed recording

AUDIO_DISCLAIMER = (
    DISCLAIMER
    + " Voice-emotion models are sensitive to microphone quality, accent, speaking style and "
      "background noise. A predicted emotion is not evidence of a person's mental state, and this "
      "endpoint performs no clinical risk assessment."
)


@router.post("/predict", summary="Predict emotion from a voice clip")
def predict_audio(
    file: UploadFile = File(..., description="Audio/video clip (wav, mp3, m4a, webm, ogg, mp4)"),
):
    data = file.file.read(MAX_AUDIO_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file is too large; the limit is {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
        )

    try:
        predictor = get_audio_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except (OSError, ValueError) as exc:  # model download / config problems
        raise HTTPException(status_code=503, detail=f"Voice model unavailable: {exc}")

    try:
        result = predictor.predict(data)
    except AudioDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:  # too short / unsupported waveform
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"Voice inference failed: {exc}")

    info = predictor.info() if hasattr(predictor, "info") else {}
    result["model"] = {
        "backend": info.get("backend"),
        "model_name": info.get("model_name"),
    }
    result.setdefault("audio", {}).update({
        "filename": file.filename,
        "content_type": file.content_type,
        "bytes": len(data),
    })
    result["distress_index"] = distress_index(result["probabilities"])
    result["disclaimer"] = AUDIO_DISCLAIMER
    return result


@router.get("/model-info")
def audio_model_info():
    try:
        info = get_audio_model_info()
    except (OSError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=f"Voice model unavailable: {exc}")
    return {**info, "disclaimer": AUDIO_DISCLAIMER}
