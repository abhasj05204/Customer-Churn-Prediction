"""FastAPI endpoints for the saved customer churn pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.feature_engineering import engineer_inference_features

DEFAULT_MODEL_PATH = Path("outputs/final_pipeline.joblib")
DEFAULT_REPORT_PATH = Path("outputs/final_evaluation.json")


class CustomerFeatures(BaseModel):
    """Raw features only; the target and customer identifier are not accepted."""
    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=72)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(gt=0, allow_inf_nan=False)
    TotalCharges: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def validate_service_dependencies(self):
        if (self.PhoneService == 'No') != (self.MultipleLines == 'No phone service'):
            raise ValueError('MultipleLines must agree with PhoneService.')
        for name in ('OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'):
            if (self.InternetService == 'No') != (getattr(self, name) == 'No internet service'):
                raise ValueError(f'{name} must agree with InternetService.')
        return self


class PredictionResponse(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    predicted_state: Literal["No Churn", "Churn"]
    decision_threshold: float = Field(gt=0, lt=1)
    model_name: str
    risk_category: Literal["Low", "Medium", "High"]


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


def _read_threshold(report_path: Path, fallback: float) -> float:
    if not report_path.is_file():
        return fallback
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        threshold = float(data.get("final_threshold", fallback))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return fallback
    return threshold if 0.0 < threshold < 1.0 else fallback


def _model_name(model: object) -> str:
    """Show the underlying classifier even when probabilities are calibrated."""
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        return type(model.named_steps["model"]).__name__
    base_estimator = getattr(model, "estimator", None)
    if base_estimator is not None and hasattr(base_estimator, "named_steps"):
        if "model" in base_estimator.named_steps:
            return f"{type(base_estimator.named_steps['model']).__name__} (calibrated)"
    return type(model).__name__


def _download_public_model_artifacts() -> tuple[Path, Path]:
    """Fetch the versioned public GitHub Release artifacts on Vercel cold start."""
    import urllib.request

    cache_dir = Path("/tmp/customer-churn-model")
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "final_pipeline.joblib"
    report_path = cache_dir / "final_evaluation.json"
    assets = (
        (model_path, "final_pipeline.joblib"),
        (report_path, "final_evaluation.json"),
    )
    for destination, filename in assets:
        if destination.is_file():
            continue
        url = (
            "https://github.com/abhasj05204/Customer-Churn-Prediction/"
            f"releases/latest/download/{filename}"
        )
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "customer-churn-api"})
            with urllib.request.urlopen(request, timeout=15) as response:
                destination.write_bytes(response.read())
        except Exception:
            destination.unlink(missing_ok=True)
    return model_path, report_path


def create_app(
    model: object | None = None,
    model_path: Path | None = None,
    threshold: float | None = None,
    report_path: Path | None = None,
) -> FastAPI:
    """Create the API; model injection is supported for tests."""
    resolved_model_path = model_path or Path(os.getenv("CHURN_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    resolved_report_path = report_path or Path(os.getenv("CHURN_REPORT_PATH", str(DEFAULT_REPORT_PATH)))
    if os.getenv("VERCEL") == "1" and not resolved_model_path.is_file():
        resolved_model_path, downloaded_report_path = _download_public_model_artifacts()
        if report_path is None and not os.getenv("CHURN_REPORT_PATH"):
            resolved_report_path = downloaded_report_path
    fallback_threshold = float(os.getenv("CHURN_THRESHOLD", "0.5"))
    chosen_threshold = fallback_threshold if threshold is None else float(threshold)
    if not 0.0 < chosen_threshold < 1.0:
        raise ValueError("decision threshold must be strictly between 0 and 1.")

    loaded_model = model
    if loaded_model is None and resolved_model_path.is_file():
        loaded_model = joblib.load(resolved_model_path)
    if threshold is None:
        chosen_threshold = _read_threshold(resolved_report_path, fallback_threshold)

    application = FastAPI(
        title="Customer Churn Prediction API",
        version="1.0.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        description=(
            "Classifies the recorded State label from customer service and billing features. "
            "The dataset does not establish a verified future prediction horizon."
        ),
    )
    application.state.model = loaded_model
    application.state.model_path = str(resolved_model_path)
    application.state.threshold = chosen_threshold
    application.state.high_threshold = max(0.70, chosen_threshold)
    application.state.model_name = _model_name(loaded_model) if loaded_model is not None else None

    allowed_origins = [
        origin.strip()
        for origin in os.getenv(
            "CHURN_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @application.get("/api/health")
    @application.get("/health")
    def health() -> dict[str, object]:
        model_loaded = application.state.model is not None
        return {"status": "ok" if model_loaded else "degraded", "model_loaded": model_loaded}

    @application.get("/api/model-info")
    @application.get("/model-info")
    def model_info() -> dict[str, object]:
        return {
            "model_loaded": application.state.model is not None,
            "model_name": application.state.model_name,
            "target": "State",
            "decision_threshold": float(application.state.threshold),
            "risk_bands": {
                "low": f"below {application.state.threshold:.1%}",
                "medium": f"{application.state.threshold:.1%} to below {application.state.high_threshold:.1%}",
                "high": f"{application.state.high_threshold:.1%} or above",
            },
        }

    @application.get("/api/analytics")
    @application.get("/analytics")
    def analytics() -> dict:
        path = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"
        if not path.is_file():
            raise HTTPException(status_code=503, detail="Dataset unavailable.")
        frame = pd.read_csv(path)
        positive = frame["State"].eq("Churn")
        segments = {}
        for column in ("Contract", "InternetService", "PaymentMethod", "gender", "SeniorCitizen"):
            groups = frame.assign(churned=positive).groupby(column, observed=True)["churned"].agg(["size", "sum"])
            segments[column] = [
                {"label": str(label), "customers": int(row["size"]), "churned": int(row["sum"]),
                 "rate": float(row["sum"] / row["size"])}
                for label, row in groups.iterrows()
            ]
        return {"customers": len(frame), "churned": int(positive.sum()),
                "churn_rate": float(positive.mean()), "segments": segments}

    @application.get("/api/evaluation")
    @application.get("/evaluation")
    def evaluation() -> dict:
        if not resolved_report_path.is_file():
            raise HTTPException(status_code=503, detail="Generate the evaluation report locally first.")
        try:
            report = json.loads(resolved_report_path.read_text(encoding="utf-8"))
            return {key: report[key] for key in ("final_model", "final_threshold", "holdout_test_evaluation", "baseline_cross_validation", "selected_calibration_method", "split")}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=503, detail="Evaluation report is incomplete.") from exc

    def predict_many(customers: list[CustomerFeatures]) -> list[PredictionResponse]:
        if application.state.model is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifact unavailable. Run 'python -m src.finalize --output-dir outputs' first.",
            )
        try:
            raw_features = pd.DataFrame([customer.model_dump() for customer in customers])
            engineered = engineer_inference_features(raw_features)
            probabilities = np.asarray(application.state.model.predict_proba(engineered), dtype=float)
            if probabilities.ndim != 2 or probabilities.shape[0] != len(customers) or probabilities.shape[1] < 2:
                raise ValueError("Model returned an invalid probability array.")
            positive = probabilities[:, 1]
            if not np.isfinite(positive).all() or ((positive < 0) | (positive > 1)).any():
                raise ValueError("Model returned an invalid churn probability.")
        except HTTPException:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=f"Could not process customer input: {exc}") from exc

        results = []
        for probability in positive:
            churn_probability = float(probability)
            label = "Churn" if churn_probability >= application.state.threshold else "No Churn"
            risk_category = "High" if churn_probability >= application.state.high_threshold else "Medium" if churn_probability >= application.state.threshold else "Low"
            results.append(PredictionResponse(
            churn_probability=churn_probability,
            predicted_state=label,
            decision_threshold=float(application.state.threshold),
            model_name=application.state.model_name or "unknown",
            risk_category=risk_category,
            ))
        return results

    @application.post("/api/predict", response_model=PredictionResponse)
    @application.post("/predict", response_model=PredictionResponse)
    def predict(customer: CustomerFeatures) -> PredictionResponse:
        return predict_many([customer])[0]

    @application.post("/api/explain")
    @application.post("/explain")
    def explain(customer: CustomerFeatures) -> dict:
        if application.state.model is None:
            raise HTTPException(status_code=503, detail="Model artifact unavailable.")
        from src.local_explanation import explain_customer
        try:
            frame = engineer_inference_features(pd.DataFrame([customer.model_dump()]))
            return explain_customer(application.state.model, frame)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/api/predict/batch", response_model=BatchPredictionResponse)
    @application.post("/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
        predictions = predict_many(request.customers)
        return BatchPredictionResponse(predictions=predictions, count=len(predictions))

    return application


app = create_app()
