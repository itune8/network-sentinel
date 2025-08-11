"""Intrusion detection inference module."""

import os
import joblib


ARTIFACTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts.pkl")


class IntrusionDetector:
    """Real-time network intrusion detector using trained ML model."""

    def __init__(self, artifacts_path=None):
        path = artifacts_path or ARTIFACTS_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model artifacts not found at {path}. Run train.py first."
            )
        artifacts = joblib.load(path)
        self.model = artifacts["model"]
        self.scaler = artifacts["scaler"]
        self.target_encoder = artifacts["target_encoder"]
        self.label_encoders = artifacts["label_encoders"]
        self.feature_cols = artifacts["feature_cols"]
        self.feature_importance = artifacts["feature_importance"]
        self.accuracy = artifacts["accuracy"]
        self.model_name = artifacts["model_name"]
