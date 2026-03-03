"""Intrusion detection inference module."""

import os
import joblib
import numpy as np
import pandas as pd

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

    def predict(self, features_dict):
        """Predict attack type from a dictionary of features.

        Returns (label, confidence, probabilities_dict).
        """
        df = pd.DataFrame([features_dict])

        for col, le in self.label_encoders.items():
            if col in df.columns:
                val = str(df[col].iloc[0])
                if val in le.classes_:
                    df[col] = le.transform([val])
                else:
                    df[col] = 0

        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0

        df = df[self.feature_cols]
        X = df.values.astype(np.float32)
        X = self.scaler.transform(X)

        prediction = self.model.predict(X)[0]
        label = self.target_encoder.inverse_transform([prediction])[0]

        probabilities = {}
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)[0]
            for cls_idx, cls_name in enumerate(self.target_encoder.classes_):
                probabilities[cls_name] = float(proba[cls_idx])

        confidence = max(probabilities.values()) if probabilities else 1.0
        return label, confidence, probabilities

    def predict_batch(self, df):
        """Predict on a DataFrame of network traffic records."""
        results = []
        for _, row in df.iterrows():
            label, confidence, proba = self.predict(row.to_dict())
            results.append({
                "prediction": label,
                "confidence": confidence,
                **{f"prob_{k}": v for k, v in proba.items()},
            })
        return pd.DataFrame(results)

    def get_top_features(self, n=15):
        """Return top N most important features."""
        if not self.feature_importance:
            return []
        sorted_feats = sorted(
            self.feature_importance.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_feats[:n]

    def get_threat_level(self, label, confidence):
        """Map prediction to a threat severity level."""
        if label == "Normal":
            return "Safe", "green"
        threat_map = {
            "DoS": ("High", "red"),
            "Probe": ("Medium", "orange"),
            "R2L": ("High", "red"),
            "U2R": ("Critical", "darkred"),
        }
        level, color = threat_map.get(label, ("Unknown", "gray"))
        if confidence < 0.5:
            level = "Low"
            color = "yellow"
        return level, color

