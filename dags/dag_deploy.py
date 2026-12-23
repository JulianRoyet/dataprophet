from datetime import timedelta
from urllib.request import Request, urlopen

from airflow.sdk import dag, task

PYTHON = "/home/airflow/project/bin/python"
MIN_GAIN = 0.01
RELOAD_URL = "http://api:8000/reload"


@dag(schedule=None, max_active_runs=1)
def deploy():
    @task.branch_external_python(python=PYTHON, expect_airflow=False)
    def evaluate_metrics(min_gain: float) -> str:
        """Return the name of the task to run next."""
        import mlflow

        from retrain import RUN_NAME
        from train import EXPERIMENT, MODEL_NAME

        client = mlflow.MlflowClient()
        runs = mlflow.search_runs(
            experiment_names=[EXPERIMENT],
            filter_string=f"attributes.run_name = '{RUN_NAME}' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
            output_format="list",
        )
        if not runs:
            raise RuntimeError(f"No {RUN_NAME} run in MLflow")
        production = client.get_model_version_by_alias(MODEL_NAME, "production")
        new = runs[0].data.metrics
        old = client.get_run(production.run_id).data.metrics
        for name in ("accuracy", "f1", "roc_auc"):
            print(f"{name}: new {new[name]:.4f}, production {old[name]:.4f}, diff {new[name] - old[name]:+.4f}")


        staging = client.get_registered_model(MODEL_NAME).aliases.get("staging")
        if not staging or client.get_model_version(MODEL_NAME, staging).run_id != runs[0].info.run_id:
            print("The latest retrained model is not @staging")
            return "skip_promotion"
        return "promote_to_production" if new["roc_auc"] - old["roc_auc"] > min_gain else "skip_promotion"

    @task.external_python(python=PYTHON, expect_airflow=False)
    def promote_to_production() -> None:
        import mlflow

        from train import MODEL_NAME

        client = mlflow.MlflowClient()
        aliases = client.get_registered_model(MODEL_NAME).aliases
        new, old = aliases["staging"], aliases["production"]
        client.set_registered_model_alias(MODEL_NAME, "previous", old) 
        client.set_registered_model_alias(MODEL_NAME, "production", new)
        client.delete_registered_model_alias(MODEL_NAME, "staging")
        print(f"Version {new} is now @production, version {old} is now @previous")

    @task(retries=2, retry_delay=timedelta(seconds=30))
    def reload_api() -> None:
        """Make the API load the new production model."""
        with urlopen(Request(RELOAD_URL, method="POST"), timeout=300) as response:
            print(response.read().decode())

    @task
    def skip_promotion() -> None:
        print("Promotion skipped: the production model stays in place (see evaluate_metrics)")

    promoted = promote_to_production()
    evaluate_metrics(MIN_GAIN) >> [promoted, skip_promotion()]
    promoted >> reload_api()


deploy()
