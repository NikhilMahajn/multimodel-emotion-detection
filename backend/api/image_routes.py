"""Image emotion API: upload a still image and get a calibrated emotion prediction.

``POST /image/predict`` accepts multipart form data (``file``) for common image formats
(JPEG/PNG/WebP/BMP/GIF).  For video-frame experiments, use the training/evaluation scripts or pass
a video path to the predictor directly; the HTTP endpoint is intentionally image-only.

Facial-expression models are sensitive to lighting, camera angle, occlusion, culture and domain
shift.  A predicted expression is not evidence of a person's mental state, and this endpoint
performs no clinical risk assessment.
"""
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.image_model import ImageDecodeError
from backend.services.image_service import get_image_model_info, get_image_predictor
from backend.services.mental_health import DISCLAIMER, distress_index

router = APIRouter(prefix="/image", tags=["image"])

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB; plenty for a phone/webcam still

IMAGE_DISCLAIMER = (
    DISCLAIMER
    + " Facial-expression models are sensitive to lighting, camera angle, occlusion, culture and "
      "domain shift. A predicted expression is not evidence of a person's mental state, and this "
      "endpoint performs no clinical risk assessment."
)


@router.post("/predict", summary="Predict emotion from a still image")
def predict_image(
    file: UploadFile = File(..., description="Image file (jpg, png, webp, bmp, gif)"),
):
    data = file.file.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image file is too large; the limit is {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )

    try:
        predictor = get_image_predictor()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except (OSError, ValueError) as exc:  # model download / config problems
        raise HTTPException(status_code=503, detail=f"Image model unavailable: {exc}")

    try:
        result = predictor.predict(data)
    except ImageDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:  # too small / unsupported image
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"Image inference failed: {exc}")

    info = predictor.info() if hasattr(predictor, "info") else {}
    result["model"] = {
        "backend": info.get("backend"),
        "model_name": info.get("model_name"),
    }
    result.setdefault("image", {}).update({
        "filename": file.filename,
        "content_type": file.content_type,
        "bytes": len(data),
    })
    result["distress_index"] = distress_index(result["probabilities"])
    result["disclaimer"] = IMAGE_DISCLAIMER
    return result


@router.get("/model-info")
def image_model_info():
    try:
        info = get_image_model_info()
    except (OSError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=f"Image model unavailable: {exc}")
    return {**info, "disclaimer": IMAGE_DISCLAIMER}
