"""Train the intrusion detection model."""

import sys
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.preprocess import generate_synthetic_dataset, encode_features


def train_model(n_samples=20000):
    """Train a Random Forest intrusion detection model."""
    print("[*] Generating synthetic network traffic dataset...")
    df = generate_synthetic_dataset(n_samples=n_samples)
    print(f"    Dataset shape: {df.shape}")
    print(f"    Class distribution:\n{df['label'].value_counts().to_string()}\n")

    print("[*] Encoding features...")
    X, y, target_le, label_encoders, scaler, feature_cols = encode_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[*] Training Random Forest classifier...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    score = rf.score(X_test, y_test)
    print(f"\n[*] Accuracy: {score:.4f}")

    return rf


if __name__ == "__main__":
    train_model()
