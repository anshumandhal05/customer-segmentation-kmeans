"""Customer segmentation with K-Means.

The script works with the Mall Customers dataset or a clearly labelled
synthetic demo dataset. It selects k with silhouette score, fits K-Means,
and writes segment profiles, assignments, metrics, and a scatter plot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

COLUMN_MAP = {
    "customerid": "customer_id",
    "customer_id": "customer_id",
    "gender": "gender",
    "age": "age",
    "annual income (k$)": "annual_income_k",
    "annual_income_k": "annual_income_k",
    "spending score (1-100)": "spending_score",
    "spending_score": "spending_score",
}
FEATURES = ["age", "annual_income_k", "spending_score"]


def make_demo_data(rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create synthetic customers for a smoke test, not for reported results."""
    rng = np.random.default_rng(seed)
    centres = np.array(
        [
            [28, 25, 80],
            [35, 45, 50],
            [45, 75, 35],
            [32, 95, 85],
            [55, 60, 20],
        ],
        dtype=float,
    )
    labels = rng.integers(0, len(centres), rows)
    values = centres[labels] + rng.normal(0, [6, 9, 11], size=(rows, 3))
    frame = pd.DataFrame(values, columns=FEATURES)
    frame["age"] = frame["age"].clip(18, 80).round().astype(int)
    frame["annual_income_k"] = frame["annual_income_k"].clip(10, 150).round(1)
    frame["spending_score"] = frame["spending_score"].clip(1, 100).round().astype(int)
    frame.insert(0, "customer_id", range(1, rows + 1))
    frame.insert(2, "gender", rng.choice(["Female", "Male"], rows))
    return frame


def load_data(path: str | None) -> pd.DataFrame:
    if path is None:
        return make_demo_data()
    frame = pd.read_csv(path)
    frame.columns = [COLUMN_MAP.get(column.strip().lower(), column.strip()) for column in frame.columns]
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    frame = frame.dropna(subset=FEATURES).copy()
    for column in FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=FEATURES)


def choose_k(scaled: np.ndarray, max_k: int = 8, seed: int = 42) -> tuple[int, dict[int, float]]:
    scores: dict[int, float] = {}
    upper = min(max_k, len(scaled) - 1)
    for k in range(2, upper + 1):
        labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(scaled)
        scores[k] = float(silhouette_score(scaled, labels))
    return max(scores, key=scores.get), scores


def segment_customers(frame: pd.DataFrame, k: int | None = None, seed: int = 42):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame[FEATURES])
    scores: dict[int, float] = {}
    if k is None:
        k, scores = choose_k(scaled, seed=seed)
    model = KMeans(n_clusters=k, n_init=20, random_state=seed)
    labels = model.fit_predict(scaled)
    result = frame.copy()
    result["segment"] = labels
    profiles = (
        result.groupby("segment")
        .agg(
            customers=("segment", "size"),
            average_age=("age", "mean"),
            average_income_k=("annual_income_k", "mean"),
            average_spending_score=("spending_score", "mean"),
        )
        .round(2)
        .reset_index()
    )
    metrics = {
        "selected_k": int(k),
        "silhouette_score": float(silhouette_score(scaled, labels)),
        "inertia": float(model.inertia_),
        "silhouette_by_k": {str(key): value for key, value in scores.items()},
    }
    return result, profiles, metrics


def save_plot(frame: pd.DataFrame, output: Path) -> None:
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        frame["annual_income_k"],
        frame["spending_score"],
        c=frame["segment"],
        cmap="tab10",
        s=45,
        alpha=0.8,
    )
    plt.xlabel("Annual income (k$)")
    plt.ylabel("Spending score (1-100)")
    plt.title("Customer segments")
    plt.colorbar(scatter, label="Segment")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Path to Mall_Customers.csv. Omit to run synthetic demo data.")
    parser.add_argument("--k", type=int, help="Number of segments. Omit to select with silhouette score.")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    frame = load_data(args.data)
    segmented, profiles, metrics = segment_customers(frame, k=args.k)
    metrics["data_source"] = args.data or "synthetic demo data"

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    segmented.to_csv(output / "segmented_customers.csv", index=False)
    profiles.to_csv(output / "segment_profiles.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_plot(segmented, output / "segments.png")
    print(profiles.to_string(index=False))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
