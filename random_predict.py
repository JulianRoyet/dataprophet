import argparse
import json
import random
import time

import pandas as pd
import requests

URL = "http://127.0.0.1:8000/predict"
TARGET = "anneedeplantation"

#
# Script pour générer des prédictions aléatoires pour tester l'API.
#

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--interval", type=float, default=5,
                        help="average seconds between two predictions")
    parser.add_argument("-m", "--duration", type=float, default=0,
                        help="total seconds to run (0 = a single prediction)")
    return parser.parse_args()


def predict_random(trees: pd.DataFrame) -> str:
    tree = trees.sample(1).iloc[0]
    features = json.loads(tree.drop(TARGET).to_json())  # missing values become null
    response = requests.post(URL, json=features, timeout=10)
    response.raise_for_status()
    return (f"{features['genre_bota']} {features['espece']}: "
            f"predicted {response.json()['year']:.0f}, actual {tree[TARGET]:.0f}")


def main() -> None:
    args = parse_args()
    # Only trees whose planting year is known, so we can compare.
    trees = pd.read_pickle("data.pkl").dropna(subset=[TARGET, "latitude", "longitude"])

    sent = failed = 0
    start = time.monotonic()
    next_at = 0.0  # seconds after the start
    try:
        while next_at <= args.duration:
            time.sleep(max(0, start + next_at - time.monotonic()))
            sent += 1
            try:
                result = predict_random(trees)
            except requests.RequestException as exc:  # keep going if the API is briefly down
                failed += 1
                result = f"FAILED: {exc}"
            print(time.strftime("%H:%M:%S"), result, flush=True)
            # Random gaps that average out to the interval, like independent visitors.
            next_at += random.expovariate(1 / args.interval)
    except KeyboardInterrupt:
        pass
    print(f"{sent} predictions in {time.monotonic() - start:.0f} s, {failed} failed")


if __name__ == "__main__":
    main()
