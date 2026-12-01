import json
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import Depends, FastAPI, HTTPException, Request
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from app.auth import require_api_key
from app.limiter import limiter
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.db import PredictionLog, SessionLocal, init_db

MODEL_PATH = Path("model.pkl")
METRICS_PATH = Path("model_metrics.json")

state: dict = {"model": None, "model_version": "unknown", "metrics": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            state["model"] = pickle.load(f)
        if METRICS_PATH.exists():
            with open(METRICS_PATH) as f:
                state["metrics"] = json.load(f)
                state["model_version"] = state["metrics"].get("model_version", "unknown")
    yield


app = FastAPI(title="Churn Prediction API", lifespan=lifespan)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)


class ScoreRequest(BaseModel):
    features: List[float] = Field(..., min_length=1)


class BatchItem(BaseModel):
    customer_id: str
    features: List[float] = Field(..., min_length=1)


class BatchRequest(BaseModel):
    items: List[BatchItem] = Field(..., min_length=1, max_length=500)


def _predict(features: List[float]) -> float:
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="model_not_loaded")
    return round(float(model.predict_proba([features])[0][1]), 4)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_version": state["model_version"],
    }


@app.get("/models/current")
async def models_current():
    return {
        "model_version": state["model_version"],
        "metrics": state["metrics"],
    }


@app.post("/customers/{customer_id}/churn-score")
async def churn_score(customer_id: str, req: ScoreRequest, _: str = Depends(require_api_key)):
    proba = _predict(req.features)
    db = SessionLocal()
    try:
        row = PredictionLog(
            customer_id=customer_id,
            input_features={"features": req.features},
            churn_probability=proba,
            model_version=state["model_version"],
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return {
            "customer_id": customer_id,
            "churn_probability": row.churn_probability,
            "model_version": row.model_version,
            "prediction_id": row.id,
        }
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"db_error: {exc}") from exc
    finally:
        db.close()


@app.post("/predictions/batch")
async def batch_predict(req: BatchRequest, _: str = Depends(require_api_key)):
    results = []
    rows = []
    for item in req.items:
        proba = _predict(item.features)
        rows.append(PredictionLog(
            customer_id=item.customer_id,
            input_features={"features": item.features},
            churn_probability=proba,
            model_version=state["model_version"],
        ))
        results.append({
            "customer_id": item.customer_id,
            "churn_probability": proba,
            "model_version": state["model_version"],
        })

    db = SessionLocal()
    try:
        db.add_all(rows)
        db.commit()
        for r, row in zip(results, rows):
            db.refresh(row)
            r["prediction_id"] = row.id
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"db_error: {exc}") from exc
    finally:
        db.close()

    return {"count": len(results), "results": results}


@app.get("/customers/{customer_id}/risk-history")
async def risk_history(customer_id: str, limit: int = 20, _: str = Depends(require_api_key)):
    db = SessionLocal()
    try:
        stmt = (
            select(PredictionLog)
            .where(PredictionLog.customer_id == customer_id)
            .order_by(PredictionLog.created_at.desc())
            .limit(limit)
        )
        rows = db.execute(stmt).scalars().all()
        if not rows:
            raise HTTPException(status_code=404, detail="no_history")
        return {
            "customer_id": customer_id,
            "count": len(rows),
            "history": [
                {
                    "prediction_id": r.id,
                    "churn_probability": r.churn_probability,
                    "model_version": r.model_version,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ],
        }
    finally:
        db.close()
