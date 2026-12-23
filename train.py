import argparse
import os

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "anneedeplantation"
NUMERIC = ["latitude", "longitude"]
CATEGORICAL = ["genre_bota", "espece", "stadededeveloppement", "hauteurarbre", "typenature"]

EXPERIMENT = "dataprophet"
MODEL_NAME = "Dataprophet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.pkl")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_pipeline(args: argparse.Namespace) -> Pipeline:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.seed,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def main() -> None:
    args = parse_args()

    df = pd.read_pickle(args.data).dropna(subset=[TARGET])
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run() as run:
        pipeline = build_pipeline(args).fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            
            "f1": f1_score(y_test, y_pred, average="weighted"),
            "roc_auc": roc_auc_score(y_test, y_proba, multi_class="ovr",
                                     average="weighted", labels=pipeline.classes_),
        }

        mlflow.log_params(pipeline.named_steps["model"].get_params())
        mlflow.log_params({
            "data": args.data,
            "n_rows": len(df),
            "n_classes": y.nunique(),
            "f1_average": "weighted",
            "roc_auc_average": "weighted one-vs-rest",
        })
        mlflow.log_metrics(metrics)

        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_test.dropna().head(1),
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",
        )

    print(f"Run {run.info.run_id}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    print(f"Registered {MODEL_NAME} version {info.registered_model_version}")


if __name__ == "__main__":
    main()
