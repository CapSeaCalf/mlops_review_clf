import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import app  # noqa: E402
from src.preprocessing import categorical_entropy, clean_text, predict_student  # noqa: E402

MODEL_PATH = ROOT / "models/sentiment_gru.pt"


def test_clean_restores_negation():
    assert clean_text("doesn't have any flaws", lemmatize=False) == "does not have any flaws"
    assert clean_text("won't work anymore", lemmatize=False) == "will not work anymore"


def test_clean_drops_single_chars():
    assert clean_text("I love it!!", lemmatize=False) == "i love it"


def test_entropy_and_ood_rule():
    probs = [
        [0.92, 0.05, 0.03],        # впевнений negative
        [0.10, 0.80, 0.10],        # впевнений neutral
        [0.02, 0.03, 0.95],        # впевнений positive
        [0.34, 0.33, 0.33],        # максимальна невизначеність -> OOD (-1)
    ]
    ent = categorical_entropy(probs, normalize=True)
    assert ent[3] > 0.99
    assert list(predict_student(probs, ood_entropy_thr=0.94, ood_idx=-1)) == [0, 1, 2, -1]


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="немає моделі models/sentiment_gru.pt")
def test_predictor_runs():
    from src.predictor import SentimentPredictor

    predictor = SentimentPredictor(model_path=MODEL_PATH, device="cpu")
    res = predictor.predict([
        "great product",
        "the speaker broke after a week",
        "central bank raised interest rates today",
    ])
    assert len(res) == 3
    for item in res:
        assert item["label"] in {"negative", "neutral", "positive", "ood_noise"}
        assert pytest.approx(sum(item["probs"].values()), abs=1e-2) == 1.0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="немає моделі models/sentiment_gru.pt")
def test_api_endpoints(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(MODEL_PATH))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        r = client.post("/predict_batch", json={"texts": ["love it!", "terrible quality"]})
        assert r.status_code == 200
        data = r.json()
        assert len(data["predictions"]) == 2
        assert client.get("/metrics").json()["total_texts"] == 2