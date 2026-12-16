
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



def plot_elbow_silhouette(metrics, output_dir):
    data = metrics[
        metrics["experiment"] == "KMeans"
    ].sort_values("k")

    if data.empty:
        raise ValueError("Missing KMeans metrics")

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    axes[0].plot(
        data["k"],
        data["training_cost"],
        marker="o",
        linewidth=2,
        color="#2563EB"
    )

    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Training Cost")
    axes[0].set_xticks(data["k"])

    axes[1].plot(
        data["k"],
        data["silhouette_cosine"],
        marker="o",
        linewidth=2,
        color="#16A34A"
    )

    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Cosine Silhouette")
    axes[1].set_xticks(data["k"])

    valid = data.dropna(
        subset=["silhouette_cosine"]
    )

    if not valid.empty:
        best = valid.loc[
            valid["silhouette_cosine"].idxmax()
        ]

        axes[1].axvline(
            best["k"],
            color="red",
            linestyle="--",
            label=f"Highest score: K={int(best['k'])}"
        )

        axes[1].legend()

    fig.suptitle("K-Means Model Evaluation")
    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "fig_elbow_silhouette.png"
    )



def plot_cluster_sizes(terms, output_dir):
    data = terms.sort_values("cluster_id")

    total = data["cluster_size"].sum()

    if total <= 0:
        raise ValueError("Invalid cluster size")

    fig, ax = plt.subplots(figsize=(13, 6))

    colors = sns.color_palette(
        "viridis",
        n_colors=len(data)
    )

    bars = ax.bar(
        data["cluster_id"].astype(str),
        data["cluster_size"],
        color=colors
    )

    labels = [
        f"{size:,}\n({size / total:.1%})"
        for size in data["cluster_size"]
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=4,
        fontsize=9
    )

    ax.set_title(
        f"Cluster Size Distribution (N = {total:,})"
    )

    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Number of Questions")
    ax.margins(y=0.20)

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "fig_cluster_sizes.png"
    )



def plot_tag_heatmap(tags, output_dir):
    if tags.empty:
        raise ValueError("No tag data available")

    selected_tags = (
        tags.groupby("tag")["tag_count"]
        .sum()
        .nlargest(20)
        .index
    )

    data = tags[
        tags["tag"].isin(selected_tags)
    ]

    matrix = data.pivot_table(
        index="cluster_id",
        columns="tag",
        values="tag_ratio_in_cluster",
        aggfunc="max"
    )

    matrix = matrix.reindex(
        index=sorted(tags["cluster_id"].unique()),
        columns=selected_tags
    )

    fig, ax = plt.subplots(
        figsize=(
            max(12, len(selected_tags) * 0.8),
            max(6, len(matrix) * 0.6)
        )
    )

    sns.heatmap(
        matrix * 100,
        cmap="Blues",
        annot=True,
        fmt=".1f",
        mask=matrix.isna(),
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={
            "label": "Tag Ratio (%)"
        },
        ax=ax
    )

    ax.set_title(
        "Cluster - Programming Tag Heatmap"
    )

    ax.set_xlabel("Programming Tags")
    ax.set_ylabel("Cluster ID")

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right"
    )

    plt.setp(
        ax.get_yticklabels(),
        rotation=0
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "fig_cluster_tag_heatmap.png"
    )



def plot_svd_2d(exports_dir, output_dir):
    path = Path(exports_dir) / "svd_sample.jsonl"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing SVD input: {path}"
        )

    with path.open(encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if len(records) < 2:
        raise ValueError("Not enough vectors for SVD")

    n_features = int(records[0]["size"])

    if n_features < 2:
        raise ValueError("SVD requires at least 2 features")

    values = []
    indices = []
    indptr = [0]
    labels = []

    for record in records:
        if int(record["size"]) != n_features:
            raise ValueError("Inconsistent vector dimensions")

        idx = record["indices"]
        val = record["values"]

        if len(idx) != len(val):
            raise ValueError("Invalid sparse vector")

        if any(i < 0 or i >= n_features for i in idx):
            raise ValueError("Invalid feature index")

        if not np.isfinite(val).all():
            raise ValueError("Invalid feature value")

        indices.extend(idx)
        values.extend(val)
        indptr.append(len(values))
        labels.append(int(record["cluster_id"]))

    matrix = csr_matrix(
        (values, indices, indptr),
        shape=(len(records), n_features),
        dtype=np.float64
    )

    svd = TruncatedSVD(
        n_components=2,
        random_state=42
    )

    coordinates = svd.fit_transform(matrix)

    data = pd.DataFrame({
        "SVD1": coordinates[:, 0],
        "SVD2": coordinates[:, 1],
        "cluster_id": labels
    })

    data["cluster_id"] = data["cluster_id"].astype(str)

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.scatterplot(
        data=data,
        x="SVD1",
        y="SVD2",
        hue="cluster_id",
        hue_order=[
            str(i) for i in sorted(set(labels))
        ],
        palette="tab20",
        alpha=0.65,
        s=25,
        linewidth=0,
        ax=ax
    )

    explained = (
        svd.explained_variance_ratio_.sum() * 100
    )

    ax.set_title(
        f"Cluster Visualization using Truncated SVD\n"
        f"N = {len(records):,} | "
        f"Explained variance = {explained:.2f}%"
    )

    ax.set_xlabel("SVD Component 1")
    ax.set_ylabel("SVD Component 2")

    ax.legend(
        title="Cluster ID",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "fig_svd_2d.png"
    )



def build_cluster_profiles(
    terms, tags, questions, output_dir
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = int(terms["cluster_size"].sum())

    if total <= 0:
        raise ValueError("Invalid total cluster size")

    records = []

    for _, row in terms.sort_values(
        "cluster_id"
    ).iterrows():

        cluster_id = int(row["cluster_id"])
        cluster_size = int(row["cluster_size"])

        cluster_tags = (
            tags[tags["cluster_id"] == cluster_id]
            .sort_values("rank")
            .head(5)
        )

        cluster_questions = (
            questions[
                questions["cluster_id"] == cluster_id
            ]
            .sort_values("rank")
            .head(3)
        )

        top_terms = ", ".join(
            str(x) for x in row["top_terms"][:10]
        )

        top_tags = ", ".join(
            cluster_tags["tag"].astype(str)
        )

        examples = " / ".join(
            cluster_questions["title"].astype(str)
        )

        records.append({
            "cluster_id": cluster_id,
            "cluster_size": cluster_size,
            "percentage": round(
                cluster_size / total * 100, 2
            ),
            "top_terms": top_terms,
            "top_tags": top_tags,
            "sample_questions": examples
        })

    profiles = pd.DataFrame(records)

    profiles.to_csv(
        output_dir / "cluster_profiles.csv",
        index=False,
        encoding="utf-8-sig"
    )

    def escape_markdown(value):
        return (
            str(value)
            .replace("|", r"\|")
            .replace("\n", " ")
            .replace("\r", " ")
        )

    with open(
        output_dir / "cluster_profiles.md",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("# Cluster Profiles\n\n")

        file.write(
            "| Cluster | Size | Percentage (%) | "
            "Top Terms | Top Tags | Sample Questions |\n"
        )

        file.write(
            "|---|---:|---:|---|---|---|\n"
        )

        for record in records:
            line = " | ".join(
                escape_markdown(value)
                for value in record.values()
            )

            file.write("| " + line + " |\n")

    print("[OK] Saved cluster_profiles.csv")
    print("[OK] Saved cluster_profiles.md")

    return profiles



def export_evaluation(metrics, external, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics.sort_values(
        ["experiment", "k"]
    ).to_csv(
        output_dir / "algorithm_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    descriptions = {
        "n_single_label_eval": "Evaluation sample size",
        "purity": "Cluster purity",
        "nmi": "Normalized Mutual Information",
        "ari": "Adjusted Rand Index",
        "v_measure": "V-measure"
    }

    missing = set(descriptions) - set(external)

    if missing:
        raise ValueError(
            f"Missing evaluation metrics: {sorted(missing)}"
        )

    rows = [
        {
            "metric": name,
            "value": external[name],
            "description": description
        }
        for name, description in descriptions.items()
    ]

    pd.DataFrame(rows).to_csv(
        output_dir / "evaluation_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("[OK] Saved algorithm_comparison.csv")
    print("[OK] Saved evaluation_summary.csv")




def main():
    args = parse_args()

    print("=" * 50)
    print("STAGE 5 - VISUALIZATION AND REPORTING")
    print("=" * 50)

    metrics, terms, tags, questions, external = (
        load_data(args.exports_dir)
    )

    if not (
        Path(args.exports_dir) / "svd_sample.jsonl"
    ).is_file():
        raise FileNotFoundError(
            "Missing svd_sample.jsonl. Run HDFS export first."
        )

    plot_elbow_silhouette(
        metrics,
        args.figures_dir
    )

    plot_cluster_sizes(
        terms,
        args.figures_dir
    )

    plot_tag_heatmap(
        tags,
        args.figures_dir
    )

    plot_svd_2d(
        args.exports_dir,
        args.figures_dir
    )

    build_cluster_profiles(
        terms,
        tags,
        questions,
        args.tables_dir
    )

    export_evaluation(
        metrics,
        external,
        args.tables_dir
    )

    print("=" * 50)
    print("STAGE 5 COMPLETED SUCCESSFULLY")
    print(f"Figures: {args.figures_dir}")
    print(f"Tables: {args.tables_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()




