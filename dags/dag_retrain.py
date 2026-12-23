from airflow.sdk import dag, task

PROJECT = "/opt/dataprophet"
PYTHON = "/home/airflow/project/bin/python"

@dag(schedule=None, max_active_runs=1)
def retrain():
    @task.bash(cwd=PROJECT)
    def run_retrain() -> str:
        return f"{PYTHON} retrain.py"

    @task.external_python(python=PYTHON, expect_airflow=False)
    def check_new_run(since_ms: str) -> None:
        import mlflow

        from retrain import RUN_NAME
        from train import EXPERIMENT

        runs = mlflow.search_runs(
            experiment_names=[EXPERIMENT],
            filter_string=f"attributes.run_name = '{RUN_NAME}' and attributes.status = 'FINISHED' "
                          f"and attributes.start_time >= {since_ms}",
            output_format="list",
        )
        if not runs:
            raise RuntimeError(f"No new {RUN_NAME} run in MLflow")
        print(f"New run {runs[0].info.run_id}: {runs[0].data.metrics}")

    run_retrain() >> check_new_run("{{ (dag_run.start_date.timestamp() * 1000) | int }}")


retrain()
