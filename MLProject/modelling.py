"""
modelling.py — dijalankan lewat MLflow Project (Kriteria 3)

    mlflow run MLProject --env-manager=local -P n_estimators=200 -P max_depth=10
"""

import argparse
import os

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models.signature import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET = "Churn"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--max_depth", type=int, default=10)
    p.add_argument("--min_samples_split", type=int, default=5)
    p.add_argument("--min_samples_leaf", type=int, default=2)
    p.add_argument("--data_dir", type=str, default=os.path.join(BASE_DIR, "telco_churn_preprocessing"))
    return p.parse_args()


def main():
    args = parse_args()
    train = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    # autolog mencatat parameter, metrik training, dan artefak bawaan
    mlflow.sklearn.autolog(log_models=False)

    # Saat dijalankan via `mlflow run`, start_run() otomatis memakai run yang sudah dibuat MLflow Project
    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        mlflow.log_metrics({
            "test_accuracy_score": accuracy_score(y_test, y_pred),
            "test_f1_score": f1_score(y_test, y_pred, average="weighted"),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
        })

        # Model disimpan di artifact path "model" agar bisa dipakai `mlflow models build-docker`
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=infer_signature(X_train, model.predict(X_train)),
            input_example=X_train.head(5),
            serialization_format="cloudpickle",  # kompatibel mlflow 2.19 dan 3.x
        )
        print("RUN_ID:", run.info.run_id)


if __name__ == "__main__":
    main()
