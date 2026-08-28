"""
SignalRetain — Real-time telecom churn inference API with strict input validation.

Run from the project root as a module:
    python -m app.main

Listens on localhost:8000 and exposes:
    GET  /          - service status summary
    GET  /health    - basic liveness check
    GET  /metadata  - trained model metadata & test metrics
    POST /predict   - score a single subscriber (supports optional threshold)
"""

import json
import logging
import os

from flask import Flask, jsonify, request

from app.utils import load_artifacts, predict_churn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("signalretain.api")

app = Flask(__name__)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
METADATA_PATH = os.path.join(APP_DIR, "model_metadata.json")

NUMERIC_BOUNDS = {
    "tenure": (0.0, 1200.0),
    "MonthlyCharges": (0.0, 5000.0),
    "TotalCharges": (0.0, 500000.0),
}

transformer, model = load_artifacts()
logger.info("SignalRetain model and transformer loaded successfully.")


def validate_customer_payload(customer: object) -> list[str]:
    """Validate subscriber payload type, non-emptiness, and numeric bounds."""
    if not isinstance(customer, dict) or not customer:
        return ["'customer' must be a non-empty JSON object with subscriber attributes."]

    errors: list[str] = []
    for field, (low, high) in NUMERIC_BOUNDS.items():
        if field in customer and customer[field] not in (None, ""):
            try:
                val = float(customer[field])
            except (TypeError, ValueError):
                errors.append(f"Field '{field}' must be numeric.")
                continue
            if val < low or val > high:
                errors.append(f"Field '{field}' ({val}) must be between {low} and {high}.")

    if "SeniorCitizen" in customer and customer["SeniorCitizen"] not in (None, ""):
        try:
            sc = int(customer["SeniorCitizen"])
            if sc not in (0, 1):
                errors.append("Field 'SeniorCitizen' must be 0 or 1.")
        except (TypeError, ValueError):
            errors.append("Field 'SeniorCitizen' must be integer 0 or 1.")

    return errors


@app.route("/", methods=["GET"])
def index():
    return (
        jsonify(
            {
                "service": "SignalRetain API",
                "status": "online",
                "endpoints": {
                    "health": "GET /health",
                    "metadata": "GET /metadata",
                    "predict": "POST /predict",
                },
            }
        ),
        200,
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "SignalRetain"}), 200


@app.route("/metadata", methods=["GET"])
def metadata():
    if not os.path.exists(METADATA_PATH):
        return jsonify({"error": "model_metadata.json not found"}), 404
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data), 200


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)

    if not isinstance(payload, dict) or "customer" not in payload:
        return (
            jsonify({"error": "Request body must be JSON with a 'customer' object."}),
            400,
        )

    customer = payload["customer"]
    validation_errors = validate_customer_payload(customer)
    if validation_errors:
        status_code = 400 if (not isinstance(customer, dict) or not customer) else 422
        return jsonify({"error": "Validation failed", "details": validation_errors}), status_code

    threshold = 0.50
    if "threshold" in payload:
        try:
            threshold = float(payload["threshold"])
            if not (0.0 < threshold < 1.0):
                return jsonify({"error": "'threshold' must be strictly between 0 and 1."}), 422
        except (TypeError, ValueError):
            return jsonify({"error": "'threshold' must be numeric."}), 422

    try:
        probability, _ = predict_churn(customer, transformer, model)
    except Exception as exc:  # noqa: BLE001 - surface any unexpected failure as HTTP 400
        logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 400

    prediction = "Yes" if probability >= threshold else "No"
    risk_tier = (
        "CRITICAL" if probability >= 0.70 else ("ELEVATED" if probability >= 0.40 else "LOW")
    )

    return (
        jsonify(
            {
                "churn_probability": round(probability, 4),
                "churn_prediction": prediction,
                "risk_tier": risk_tier,
                "threshold_used": round(threshold, 4),
            }
        ),
        200,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
