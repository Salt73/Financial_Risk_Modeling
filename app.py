"""Bondora European P2P Lending — Credit Risk & Return Prediction Web App (Flask)."""
from __future__ import annotations

from pathlib import Path
import pickle
from typing import List, Tuple

from flask import Flask, jsonify, render_template, request
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

FEATURE_NAMES: Tuple[str, ...] = (
    "InterestAndPenaltyBalance",
    "PrincipalBalance",
    "PrincipalPaymentsMade",
    "PrincipalOverdueBySchedule",
    "NextPaymentNr",
    "StageActiveSince_week",
    "StageActiveSince_month",
    "StageActiveSince_day",
    "NrOfScheduledPayments",
    "MaturityDate_Last_year",
    "Amount",
    "Interest",
    "IncomeTotal",
    "LiabilitiesTotal",
    "LoanDuration",
)

with (BASE_DIR / "classification_model_pipeline").open("rb") as f:
    Classification_Model = pickle.load(f)

with (BASE_DIR / "regression_model_pipeline").open("rb") as f:
    Regression_Model = pickle.load(f)

app = Flask(__name__)


def _parse_features_from_form(form) -> List[float]:
    values: List[float] = []
    for idx in range(1, len(FEATURE_NAMES) + 1):
        raw = form.get(f"Feature{idx}")
        if raw is None or str(raw).strip() == "":
            raise ValueError(f"Missing required field: Feature{idx} ({FEATURE_NAMES[idx - 1]})")
        try:
            values.append(float(raw))
        except ValueError as exc:
            raise ValueError(f"Invalid number for Feature{idx} ({FEATURE_NAMES[idx - 1]}): {raw!r}") from exc
    return values


def _predict_vector(values: List[float]) -> dict:
    features = [np.array(values, dtype=float)]
    pred_class = int(Classification_Model.predict(features)[0])
    if pred_class == 0:
        return {
            "status": "Defaulted",
            "defaulted": True,
            "roi": None,
            "ela": None,
            "emi": None,
        }
    pred_reg = Regression_Model.predict(features)[0]
    return {
        "status": "Not Defaulted",
        "defaulted": False,
        "roi": round(float(pred_reg[0]), 2),
        "ela": round(float(pred_reg[1]), 2),
        "emi": round(float(pred_reg[2]), 2),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/results", methods=["POST"])
def results():
    try:
        values = _parse_features_from_form(request.form)
        out = _predict_vector(values)
    except ValueError as exc:
        return render_template(
            "results.html",
            message=f"Input Error: {exc}",
            pred_class="Invalid Input",
            pred_roi="--",
            pred_ela="--",
            pred_emi="--",
        ), 400

    if out["defaulted"]:
        return render_template(
            "results.html",
            message="Sorry, You are",
            pred_class="Defaulted",
            pred_roi="--",
            pred_ela="--",
            pred_emi="--",
        )
    return render_template(
        "results.html",
        message="You are",
        pred_class="Not Defaulted",
        pred_roi=out["roi"],
        pred_ela=out["ela"],
        pred_emi=out["emi"],
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON prediction endpoint accepting either a 15-element `features` list or named fields."""
    payload = request.get_json(silent=True) or {}
    try:
        if "features" in payload and isinstance(payload["features"], list):
            if len(payload["features"]) != len(FEATURE_NAMES):
                raise ValueError(f"Expected {len(FEATURE_NAMES)} numeric features, got {len(payload['features'])}.")
            values = [float(x) for x in payload["features"]]
        else:
            values = [float(payload[name]) for name in FEATURE_NAMES]
        return jsonify(_predict_vector(values))
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc), "expected_features": list(FEATURE_NAMES)}), 400


if __name__ == "__main__":
    app.run(debug=False)
