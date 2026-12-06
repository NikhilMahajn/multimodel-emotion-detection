"""API contract tests for the voice endpoint using a fake predictor (no model download)."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api import audio_routes
from backend.main import app
from backend.models.audio_model import AudioDecodeError
from backend.models.text_model import EMOTIONS, build_prediction

PROBS = np.array([0.08, 0.04, 0.12, 0.56, 0.05, 0.10, 0.05])


class FakeAudioPredictor:
    cfg = {"labels": list(EMOTIONS), "top_k": 3}

    def predict(self, source, return_embedding=False):
        result = build_prediction(self.cfg, PROBS)
        result["audio"] = {"duration_seconds": 1.25, "sample_rate": 16000,
                           "max_seconds": 10.0}
        return result

    def info(self):
        return {"backend": "fake-audio", "model_name": "fake-voice-model",
                "labels": list(EMOTIONS), "embedding_dim": 256}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(audio_routes, "get_audio_predictor", lambda: FakeAudioPredictor())
    monkeypatch.setattr(audio_routes, "get_audio_model_info", lambda: FakeAudioPredictor().info())
    return TestClient(app)


def test_audio_predict_returns_shared_and_audio_fields(client):
    response = client.post(
        "/audio/predict",
        files={"file": ("clip.wav", b"fake wav bytes", "audio/wav")},
    )
    assert response.status_code == 200
    body = response.json()
    for key in ("label", "confidence", "probabilities", "top_k", "sentiment",
                "uncertainty", "is_uncertain", "distress_index", "model", "audio",
                "disclaimer"):
        assert key in body
    assert body["label"] == "anger"
    assert body["model"]["backend"] == "fake-audio"
    assert body["audio"]["filename"] == "clip.wav"
    assert body["audio"]["bytes"] == len(b"fake wav bytes")
    assert body["audio"]["duration_seconds"] == 1.25
    assert body["distress_index"]["level"] in ("low", "moderate", "high")


def test_audio_predict_rejects_empty_upload(client):
    response = client.post(
        "/audio/predict",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400


def test_audio_predict_rejects_undecodable_audio(client, monkeypatch):
    class BrokenPredictor(FakeAudioPredictor):
        def predict(self, source, return_embedding=False):
            raise AudioDecodeError("bad audio")

    monkeypatch.setattr(audio_routes, "get_audio_predictor", lambda: BrokenPredictor())
    response = client.post(
        "/audio/predict",
        files={"file": ("clip.wav", b"not audio", "audio/wav")},
    )
    assert response.status_code == 400
    assert "bad audio" in response.json()["detail"]


def test_audio_predict_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(audio_routes, "MAX_AUDIO_BYTES", 8)
    response = client.post(
        "/audio/predict",
        files={"file": ("big.wav", b"x" * 9, "audio/wav")},
    )
    assert response.status_code == 413


def test_audio_model_info(client):
    body = client.get("/audio/model-info").json()
    assert body["backend"] == "fake-audio"
    assert body["labels"] == EMOTIONS
    assert body["embedding_dim"] == 256
    assert "disclaimer" in body
