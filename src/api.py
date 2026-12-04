import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import load_config
from src.predictor import SentimentPredictor
from fastapi.responses import RedirectResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sentiment_api")

ROOT = Path(__file__).resolve().parents[1]


# ---------- Pydantic-схеми запитів та відповідей ----------

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, examples=["Great sound, but battery dies fast."])
    ood_thr: Optional[float] = Field(None, ge=0.0, le=1.0, description="Кастомний поріг ентропії для OOD")


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=512, examples=[["Love it!", "Central bank raised rates."]])
    ood_thr: Optional[float] = Field(None, ge=0.0, le=1.0)


class PredictionItem(BaseModel):
    text: str
    label: str
    is_ood: bool
    entropy: float
    probs: dict[str, float]


class BatchPredictResponse(BaseModel):
    predictions: list[PredictionItem]
    ood_thr_used: float
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    default_ood_thr: float


# ---------- Lifespan (ініціалізація моделі при старті) ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = Path(os.getenv("CONFIG_PATH", ROOT / "configs/config.yaml"))
    cfg = load_config(config_path)

    model_env = os.getenv("MODEL_PATH")
    model_path = Path(model_env) if model_env else (ROOT / cfg.paths["model_artifact"])
    if not model_path.exists():
        raise FileNotFoundError(f"Чекпоїнт моделі не знайдено: {model_path}")

    predictor = SentimentPredictor(
        model_path=model_path,
        device=cfg.inference["device"],
        ood_thr=cfg.inference["default_ood_thr"],
    )

    app.state.cfg = cfg
    app.state.predictor = predictor
    app.state.stats = {
        "total_texts": 0,
        "ood_count": 0,
        "entropy_sum": 0.0,
        "label_counts": {"negative": 0, "neutral": 0, "positive": 0, "ood_noise": 0},
    }

    logger.info(
        "Сервіс запущено | model=%s | device=%s | OOD_THR=%.2f",
        model_path.name,
        predictor.device,
        predictor.ood_thr,
    )
    yield
    logger.info("Зупинка сервісу...")


app = FastAPI(
    title="Review Sentiment & OOD Classifier API",
    version="1.0.0",
    lifespan=lifespan,
)


def _record_telemetry(app_state, results: list[dict], latency_ms: float):
    stats = app_state.stats
    n = len(results)
    ood_n = sum(1 for r in results if r["is_ood"])
    ent_sum = sum(r["entropy"] for r in results)

    stats["total_texts"] += n
    stats["ood_count"] += ood_n
    stats["entropy_sum"] += ent_sum
    for r in results:
        lbl = r["label"]
        stats["label_counts"][lbl] = stats["label_counts"].get(lbl, 0) + 1

    if app_state.cfg.api.get("log_predictions", True):
        logger.info(
            "batch=%d | ood=%d (%.1f%%) | mean_H=%.3f | latency=%.1fms",
            n,
            ood_n,
            100.0 * ood_n / max(n, 1),
            ent_sum / max(n, 1),
            latency_ms,
        )


# ---------- Ендпоїнти ----------

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    predictor: SentimentPredictor | None = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель ще не ініціалізована")
    return HealthResponse(
        status="ok",
        model_loaded=True,
        device=str(predictor.device),
        default_ood_thr=predictor.ood_thr,
    )


@app.get("/metrics", tags=["System"])
def get_metrics():
    """Базова телеметрія трафіку для моніторингу OOD-рейту та дрифту ентропії."""
    stats = app.state.stats
    total = stats["total_texts"]
    return {
        "total_texts": total,
        "ood_count": stats["ood_count"],
        "ood_rate": round(stats["ood_count"] / total, 4) if total > 0 else 0.0,
        "mean_entropy": round(stats["entropy_sum"] / total, 4) if total > 0 else 0.0,
        "label_counts": stats["label_counts"],
    }


@app.post("/predict", response_model=PredictionItem, tags=["Inference"])
def predict_single(req: PredictRequest):
    predictor: SentimentPredictor = app.state.predictor
    cfg = app.state.cfg

    t0 = time.perf_counter()
    res = predictor.predict(
        texts=[req.text],
        ood_thr=req.ood_thr,
        preprocess=cfg.inference["preprocess"],
    )[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    _record_telemetry(app.state, [res], latency_ms)
    return PredictionItem(**res)


@app.post("/predict_batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(req: BatchPredictRequest):
    predictor: SentimentPredictor = app.state.predictor
    cfg = app.state.cfg

    t0 = time.perf_counter()
    results = predictor.predict(
        texts=req.texts,
        ood_thr=req.ood_thr,
        batch_size=cfg.inference["batch_size"],
        preprocess=cfg.inference["preprocess"],
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    _record_telemetry(app.state, results, latency_ms)
    used_thr = req.ood_thr if req.ood_thr is not None else predictor.ood_thr
    return BatchPredictResponse(
        predictions=[PredictionItem(**r) for r in results],
        ood_thr_used=used_thr,
        latency_ms=round(latency_ms, 2),
    )


if __name__ == "__main__":
    cfg = load_config(ROOT / "configs/config.yaml")
    uvicorn.run(
        "src.api:app",
        host=cfg.api["host"],
        port=cfg.api["port"],
        reload=False,
    )