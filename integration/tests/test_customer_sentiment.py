"""Validation, registry, and privacy checks for the new review model adapter."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mall_system import api
from mall_system.database import Base, PredictionRun
from mall_system.evaluation import evaluations
from mall_system.inference import MODEL_KEYS, run_inference

class CustomerSentimentTests(unittest.TestCase):
    def test_registry_has_seven_models_and_sentiment_validation_metrics(self):
        self.assertEqual(len(MODEL_KEYS), 7)
        row = next(item for item in evaluations() if item["key"] == "customer_sentiment")
        self.assertIn("validation log only", row["evaluation_status"].lower())
        self.assertIsNone(row["sample_count"])
        self.assertIn("validation_accuracy", row["metrics"])

    def test_request_rejects_bad_thresholds_empty_reviews_and_store_mismatch(self):
        with self.assertRaises(ValidationError): api.SentimentInput(reviews=["A review"], low=.7, high=.6)
        with self.assertRaises(ValidationError): api.SentimentInput(reviews=["A", "B"], stores=["Store A"])
        with self.assertRaises(ValidationError): api.SentimentInput(reviews=["   "])

    def test_run_record_never_persists_raw_reviews(self):
        raw_review = "PRIVATE REVIEW CONTENT SHOULD NOT BE STORED"
        with tempfile.TemporaryDirectory() as directory:
            engine = create_engine(f"sqlite:///{Path(directory) / 'sentiment-test.sqlite3'}")
            Base.metadata.create_all(engine)
            factory = sessionmaker(bind=engine, expire_on_commit=False)
            prediction = {"summary":{"total":1,"positive":1,"neutral":0,"negative":0,"average_p_positive":.98},
                          "predictions":[{"review_index":1,"sentiment":"positive","p_positive":.98}],"stores":[]}
            with patch.object(api, "SessionLocal", factory), patch.object(api, "run_inference", return_value=prediction):
                response = api._execute("customer_sentiment", {"reviews":[raw_review],"low":.4,"high":.6,"review_count":1})
            self.assertEqual(response["status"], "success")
            with factory() as db:
                row = db.scalar(select(PredictionRun).where(PredictionRun.id == response["run_id"]))
                persisted = repr((row.input_data,row.result_data))
            self.assertNotIn(raw_review, persisted)
            self.assertEqual(row.input_data["review_count"],1)
            engine.dispose()

    def test_failed_inference_also_redacts_raw_review_from_error_run(self):
        raw_review = "PRIVATE FAILING REVIEW"
        with tempfile.TemporaryDirectory() as directory:
            engine = create_engine(f"sqlite:///{Path(directory) / 'sentiment-error-test.sqlite3'}")
            Base.metadata.create_all(engine)
            factory = sessionmaker(bind=engine, expire_on_commit=False)
            with patch.object(api, "SessionLocal", factory), patch.object(api, "run_inference", side_effect=RuntimeError("local model unavailable")):
                with self.assertRaises(api.HTTPException):
                    api._execute("customer_sentiment", {"reviews":[raw_review],"low":.4,"high":.6,"review_count":1})
            with factory() as db:
                row = db.scalar(select(PredictionRun))
                persisted = repr((row.input_data,row.result_data,row.error))
            self.assertEqual(row.status,"error")
            self.assertNotIn(raw_review,persisted)
            engine.dispose()

    def test_actual_local_artifact_returns_sentiment_without_review_text(self):
        result = run_inference("customer_sentiment", {"reviews":["Wonderful service and excellent food.","Terrible service and cold food."],"low":.4,"high":.6})
        self.assertEqual(result["summary"]["total"],2)
        self.assertIn(result["predictions"][0]["sentiment"],{"positive","negative","neutral"})
        self.assertNotIn("review",result["predictions"][0])
        self.assertIn("independent held-out test report",result["note"])

if __name__ == "__main__": unittest.main(verbosity=2)
