"""Train the intrusion detection model."""

import sys
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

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
        n_estimators=150,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    score = rf.score(X_test, y_test)
    print(f"\n[*] Random Forest accuracy: {score:.4f}")

    y_pred = rf.predict(X_test)
    print("\n" + classification_report(
        y_test, y_pred, target_names=target_le.classes_
    ))

    return rf


if __name__ == "__main__":
    train_model()
