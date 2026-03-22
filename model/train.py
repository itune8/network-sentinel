"""Train the intrusion detection model."""

import sys
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.preprocess import generate_synthetic_dataset, encode_features


def train_model(n_samples=20000):
    """Train an ensemble intrusion detection model."""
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

    print("[*] Training Gradient Boosting classifier...")
    gb = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=8,
        learning_rate=0.1,
        random_state=42,
    )
    gb.fit(X_train, y_train)

    rf_score = rf.score(X_test, y_test)
    gb_score = gb.score(X_test, y_test)
    print(f"\n[*] Random Forest accuracy:      {rf_score:.4f}")
    print(f"[*] Gradient Boosting accuracy:  {gb_score:.4f}")

    best_model = rf if rf_score >= gb_score else gb
    best_name = "Random Forest" if rf_score >= gb_score else "Gradient Boosting"
    print(f"\n[*] Selected model: {best_name}")

    y_pred = best_model.predict(X_test)
    print("\n" + classification_report(
        y_test, y_pred, target_names=target_le.classes_
    ))

    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring="accuracy")
    print(f"[*] 5-Fold CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    feature_importance = None
    if hasattr(best_model, "feature_importances_"):
        feature_importance = dict(
            zip(feature_cols, best_model.feature_importances_)
        )

    model_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"
    )
    artifacts = {
        "model": best_model,
        "scaler": scaler,
        "target_encoder": target_le,
        "label_encoders": label_encoders,
        "feature_cols": feature_cols,
        "feature_importance": feature_importance,
        "accuracy": max(rf_score, gb_score),
        "model_name": best_name,
    }
    artifact_path = os.path.join(model_dir, "artifacts.pkl")
    joblib.dump(artifacts, artifact_path)
    print(f"\n[+] Model artifacts saved to {artifact_path}")

    return artifacts


if __name__ == "__main__":
    train_model()
