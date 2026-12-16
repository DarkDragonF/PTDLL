
"""Stage 5 - Visualization and reporting (TV5)."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 5: Visualization and reporting"
    )

    parser.add_argument(
        "--exports-dir",
        default="outputs/hdfs_exports"
    )
    parser.add_argument(
        "--figures-dir",
        default="outputs/figures"
    )
    parser.add_argument(
        "--tables-dir",
        default="outputs/tables"
    )

    return parser.parse_args()


def validate_columns(data, columns, name):
    missing = set(columns) - set(data.columns)

    if missing:
        raise ValueError(
            f"{name}: Missing columns {sorted(missing)}"
        )


def load_data(exports_dir):
    path = Path(exports_dir)

    required_files = [
        "metrics_summary.csv",
        "cluster_top_terms.parquet",
        "cluster_top_tags.parquet",
        "cluster_sample_questions.parquet",
        "external_eval_metrics.json"
    ]

    for name in required_files:
        if not (path / name).exists():
            raise FileNotFoundError(
                f"Missing input: {path / name}"
            )

    metrics = pd.read_csv(
        path / "metrics_summary.csv"
    )

    terms = pd.read_parquet(
        path / "cluster_top_terms.parquet"
    )

    tags = pd.read_parquet(
        path / "cluster_top_tags.parquet"
    )

    questions = pd.read_parquet(
        path / "cluster_sample_questions.parquet"
    )

    with open(
        path / "external_eval_metrics.json",
        encoding="utf-8"
    ) as file:
        external = json.load(file)

    validate_columns(metrics, [
        "experiment", "k", "training_cost",
        "silhouette_cosine", "runtime_sec"
    ], "metrics_summary")

    validate_columns(terms, [
        "cluster_id", "cluster_size",
        "top_terms", "top_weights"
    ], "cluster_top_terms")

    validate_columns(tags, [
        "cluster_id", "tag", "tag_count",
        "tag_ratio_in_cluster", "rank"
    ], "cluster_top_tags")

    validate_columns(questions, [
        "cluster_id", "id", "title",
        "dist_to_centroid", "tags", "rank"
    ], "cluster_sample_questions")

    if metrics.empty or terms.empty:
        raise ValueError("Empty clustering results")

    print(f"[OK] Metrics: {len(metrics)} rows")
    print(f"[OK] Clusters: {len(terms)}")
    print(f"[OK] Tags: {len(tags)} rows")
    print(f"[OK] Questions: {len(questions)} rows")

    return metrics, terms, tags, questions, external


def save_figure(fig, output_dir, filename):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[OK] Saved {filename}")
