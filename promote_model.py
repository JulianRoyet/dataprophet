import argparse
import os
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


def show_versions(client: MlflowClient, model) -> None:
    print(model.name)
    versions = client.search_model_versions(f"name = '{model.name}'")
    for v in sorted(versions, key=lambda v: int(v.version)):
        metrics = client.get_run(v.run_id).data.metrics
        scores = "  ".join(f"{name}={value:.3f}" for name, value in sorted(metrics.items())
                           if not name.startswith("production_"))
        aliases = " ".join(f"@{a}" for a, version in model.aliases.items() if version == v.version)
        print(f"  {v.version}  {scores}  {aliases}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--version")
    parser.add_argument("--alias")
    args = parser.parse_args()

    client = MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    models = client.search_registered_models()
    if not models:
        sys.exit("No registered models yet: run train.py first.")
    for model in models:
        show_versions(client, model)

    default = models[0].name
    name = args.model or input(f"Model [{default}]: ").strip() or default
    version = args.version or input("Version: ").strip()
    alias = args.alias or input("Alias: ").strip()

    try:
        previous = client.get_registered_model(name).aliases.get(alias)
        client.set_registered_model_alias(name, alias, version)
    except MlflowException as exc:
        sys.exit(f"Nothing changed: {exc.message}")

    before = f"version {previous}" if previous else "new alias"
    print(f"{name} @{alias}: {before} -> version {version}")


if __name__ == "__main__":
    main()
