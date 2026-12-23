import argparse
import os
import sys
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from train import CATEGORICAL, EXPERIMENT, MODEL_NAME, NUMERIC, TARGET

RUN_NAME = "churn-prediction-retrain"
FEATURES = NUMERIC + CATEGORICAL


def evaluate(model, test: pd.DataFrame) -> dict[str, float]:
    X, y = test[FEATURES], test[TARGET]
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "f1": f1_score(y, y_pred, average="weighted"),
        "roc_auc": roc_auc_score(y, model.predict_proba(X), multi_class="ovr",
                                 average="weighted", labels=model.classes_),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.pkl")
    parser.add_argument("--feedback", default="data/retrain_dataset.csv")
    parser.add_argument("--threshold", type=float, default=0.95)
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    try:
        with tempfile.TemporaryDirectory() as folder:
            production = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@production", dst_path=folder)
    except MlflowException as exc:
        sys.exit(f"No production model to compare with: {exc.message}")

    df = pd.read_pickle(args.data).dropna(subset=[TARGET])
    train, test = train_test_split(
        df, test_size=0.2, random_state=production[-1].random_state, stratify=df[TARGET])
    
    feedback = pd.read_csv(args.feedback) if Path(args.feedback).exists() else pd.DataFrame()
    print(f"Feedback: {len(feedback)} row(s) in {args.feedback}")
    if len(feedback):
        train = pd.concat([train, feedback.rename(columns={"label": TARGET})])

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=RUN_NAME):
        model = clone(production).fit(train[FEATURES], train[TARGET])
        new, old = evaluate(model, test), evaluate(production, test)
        promoted = new["roc_auc"] > args.threshold

        mlflow.log_params(model[-1].get_params())
        mlflow.log_params({
            "data": args.data,
            "n_rows": len(df) + len(feedback),
            "feedback_rows": len(feedback),
            "threshold": args.threshold,
        })
        mlflow.log_metrics(new)
        mlflow.log_metrics({f"production_{name}": value for name, value in old.items()})
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=test[FEATURES].dropna().head(1),
            registered_model_name=MODEL_NAME if promoted else None,
            serialization_format="cloudpickle",
        )

    print(f"{'':10}{'new':>8}{'prod':>8}{'diff':>8}")
    for name in new:
        print(f"{name:10}{new[name]:8.3f}{old[name]:8.3f}{new[name] - old[name]:+8.3f}")

    if promoted:
        MlflowClient().set_registered_model_alias(MODEL_NAME, "staging", info.registered_model_version)
        print(f"ROC AUC above {args.threshold}: version {info.registered_model_version} is now @staging")
    else:
        print(f"ROC AUC not above {args.threshold}: not registered, @staging unchanged")


if __name__ == "__main__":
    main()
