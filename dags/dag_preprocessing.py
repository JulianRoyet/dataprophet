import csv
from pathlib import Path

from airflow.sdk import dag, task
from pydantic import ValidationError

from schemas import HelpData

PROJECT = Path("/opt/dataprophet")
HELP_DATA = PROJECT / "help_data"
CSV_FILE = PROJECT / "data" / "retrain_dataset.csv"


@dag(schedule=None)
def preprocessing():
    @task
    def load_and_validate() -> list[dict]:
        rows = []
        files = sorted(HELP_DATA.glob("*.json"))
        for f in files:
            try:
                rows.append(HelpData.model_validate_json(f.read_bytes()).model_dump())
            except ValidationError as exc:
                print(f"Skipped {f.name}: {exc}")
        print(f"{len(rows)} valid file(s) out of {len(files)}")
        return rows

    @task
    def write_csv(rows: list[dict]) -> None:
        with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(HelpData.model_fields))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} row(s) written to {CSV_FILE}")

    write_csv(load_and_validate())


preprocessing()
