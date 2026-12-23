import pendulum
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import chain, dag


@dag(schedule="0 6 * * 1",
     start_date=pendulum.datetime(2026, 12, 23, tz="Europe/Paris"), max_active_runs=1)
def mlops_weekly():
    chain(*[
        TriggerDagRunOperator(task_id=dag_id, trigger_dag_id=dag_id, wait_for_completion=True,
                              poke_interval=10, fail_when_dag_is_paused=True)
        for dag_id in ("preprocessing", "retrain", "deploy")
    ])


mlops_weekly()
