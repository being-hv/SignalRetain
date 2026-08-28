"""Automated Flask API and validation tests for SignalRetain."""

import json
import unittest
from pathlib import Path

from app.main import app


class TestSignalRetainAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        sample_path = Path(__file__).resolve().parents[1] / "test_data" / "sample_input.json"
        self.sample_payload = json.loads(sample_path.read_text(encoding="utf-8"))

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

    def test_metadata_endpoint(self):
        resp = self.client.get("/metadata")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn("test_metrics", body)

    def test_predict_valid_sample(self):
        resp = self.client.post("/predict", json=self.sample_payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn("churn_probability", body)
        self.assertIn(body["churn_prediction"], ("Yes", "No"))
        self.assertIn(body["risk_tier"], ("CRITICAL", "ELEVATED", "LOW"))

    def test_predict_rejects_empty_customer(self):
        resp = self.client.post("/predict", json={"customer": {}})
        self.assertEqual(resp.status_code, 400)

    def test_predict_rejects_negative_charges(self):
        bad = {"customer": {**self.sample_payload["customer"], "MonthlyCharges": -15.0}}
        resp = self.client.post("/predict", json=bad)
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
