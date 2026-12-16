"""Stage 5 (Cục bộ - TV5): Sinh các biểu đồ 300 DPI và bảng hồ sơ cụm cho báo cáo Word.

Đầu vào: outputs/hdfs_exports/
Đầu ra : outputs/figures/{fig_elbow_silhouette.png, fig_cluster_sizes.png, fig_cluster_tag_heatmap.png, fig_svd_2d.png}
         outputs/tables/{cluster_profiles.csv, cluster_profiles.md, algorithm_comparison.csv, evaluation_summary.csv}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import (
    COL_CLUSTER_ID,
    COL_CLUSTER_SIZE,
    COL_DIST_TO_CENTROID,
    COL_EXPERIMENT,
    COL_ID,
    COL_K,
    COL_RANK,
    COL_RUNTIME_SEC,
    COL_SILHOUETTE_COSINE,
    COL_TAG,
    COL_TAG_COUNT,
    COL_TAG_RATIO_IN_CLUSTER,
    COL_TAGS,
    COL_TITLE,
    COL_TOP_TERMS,
    COL_TRAINING_COST,
    DEFAULT_SEED,
    LOCAL_OUTPUTS_EXPORTS_DIR,
    LOCAL_OUTPUTS_FIGURES_DIR,
    LOCAL_OUTPUTS_TABLES_DIR,
)

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"

DEFAULT_HEATMAP_TOP_TAGS = 10


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho Stage 5."""
    parser = argparse.ArgumentParser(description="Stage 5: Trực quan hóa kết quả phân cụm")
    parser.add_argument("--exports-dir", default=LOCAL_OUTPUTS_EXPORTS_DIR)
    parser.add_argument("--figures-dir", default=LOCAL_OUTPUTS_FIGURES_DIR)
    parser.add_argument("--tables-dir", default=LOCAL_OUTPUTS_TABLES_DIR)
    parser.add_argument("--top-tags-heatmap", type=int, default=DEFAULT_HEATMAP_TOP_TAGS)
    return parser.parse_args(argv)


def validate_columns(data: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    """Kiểm tra DataFrame chứa đủ các cột bắt buộc."""
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(f"{name}: Thiếu cột bắt buộc {sorted(missing)}")


def load_data(
    exports_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Đọc và kiểm tra schema toàn bộ tệp tổng hợp từ HDFS."""
    path = Path(exports_dir)
    required_files = [
        "metrics_summary.csv",
        "cluster_top_terms.parquet",
        "cluster_top_tags.parquet",
        "cluster_sample_questions.parquet",
        "external_eval_metrics.json",
    ]

    for name in required_files:
        if not (path / name).exists():
            raise FileNotFoundError(f"Thiếu tệp đầu vào: {path / name}")

    metrics = pd.read_csv(path / "metrics_summary.csv")
    terms = pd.read_parquet(path / "cluster_top_terms.parquet")
    tags = pd.read_parquet(path / "cluster_top_tags.parquet")
    questions = pd.read_parquet(path / "cluster_sample_questions.parquet")
    with open(path / "external_eval_metrics.json", encoding="utf-8") as file:
        external = json.load(file)

    validate_columns(
        metrics,
        [COL_EXPERIMENT, COL_K, COL_TRAINING_COST, COL_SILHOUETTE_COSINE, COL_RUNTIME_SEC],
        "metrics_summary",
    )
    validate_columns(terms, [COL_CLUSTER_ID, COL_CLUSTER_SIZE, COL_TOP_TERMS, "top_weights"], "cluster_top_terms")
    validate_columns(
        tags,
        [COL_CLUSTER_ID, COL_TAG, COL_TAG_COUNT, COL_TAG_RATIO_IN_CLUSTER, COL_RANK],
        "cluster_top_tags",
    )
    validate_columns(
        questions,
        [COL_CLUSTER_ID, COL_ID, COL_TITLE, COL_DIST_TO_CENTROID, COL_TAGS, COL_RANK],
        "cluster_sample_questions",
    )

    if metrics.empty or terms.empty:
        raise ValueError("Dữ liệu kết quả phân cụm rỗng")

    print(f"[OK] Metrics: {len(metrics)} dòng")
    print(f"[OK] Số cụm: {len(terms)}")
    print(f"[OK] Top Tags: {len(tags)} dòng")
    print(f"[OK] Câu hỏi đại diện: {len(questions)} dòng")

    return metrics, terms, tags, questions, external


def save_figure(fig: plt.Figure, output_dir: str | Path, filename: str) -> Path:
    """Lưu biểu đồ PNG ở độ phân giải 300 DPI."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / filename

    fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Đã lưu {target}")
    return target


def plot_elbow_silhouette(metrics: pd.DataFrame, output_dir: str | Path) -> Path:
    """Vẽ 2 biểu đồ cạnh nhau: Training Cost (Elbow) và Silhouette Score (Cosine) theo K."""
    data = metrics[metrics[COL_EXPERIMENT].astype(str).str.strip() == "KMeans"].copy()
    if data.empty:
        raise ValueError("Thiếu dữ liệu thử nghiệm KMeans trong metrics_summary.csv")

    data[COL_K] = pd.to_numeric(data[COL_K])
    data[COL_TRAINING_COST] = pd.to_numeric(data[COL_TRAINING_COST])
    data[COL_SILHOUETTE_COSINE] = pd.to_numeric(data[COL_SILHOUETTE_COSINE], errors="coerce")
    data = data.sort_values(COL_K)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        data[COL_K],
        data[COL_TRAINING_COST],
        marker="o",
        linewidth=2,
        color="#2563EB",
    )
    axes[0].set_title("Phương pháp Elbow (Training Cost theo K)")
    axes[0].set_xlabel("Số cụm (K)")
    axes[0].set_ylabel("Training Cost (WSSSE Cosine)")
    axes[0].set_xticks(data[COL_K])

    axes[1].plot(
        data[COL_K],
        data[COL_SILHOUETTE_COSINE],
        marker="o",
        linewidth=2,
        color="#16A34A",
    )
    axes[1].set_title("Chỉ số Silhouette (Cosine) theo K")
    axes[1].set_xlabel("Số cụm (K)")
    axes[1].set_ylabel("Cosine Silhouette")
    axes[1].set_xticks(data[COL_K])

    valid = data.dropna(subset=[COL_SILHOUETTE_COSINE])
    if not valid.empty:
        best = valid.loc[valid[COL_SILHOUETTE_COSINE].idxmax()]
        axes[1].axvline(
            best[COL_K],
            color="#DC2626",
            linestyle="--",
            label=f"Cao nhất: K = {int(best[COL_K])} ({best[COL_SILHOUETTE_COSINE]:.4f})",
        )
        axes[1].legend()

    fig.suptitle("Đánh giá lựa chọn số cụm K cho K-Means (TF-IDF + Cosine)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, output_dir, "fig_elbow_silhouette.png")


def plot_cluster_sizes(terms: pd.DataFrame, output_dir: str | Path) -> Path:
    """Vẽ biểu đồ thanh ngang phân bố số lượng và tỷ lệ % câu hỏi theo từng cụm."""
    data = terms.sort_values(COL_CLUSTER_ID).copy()
    total = int(data[COL_CLUSTER_SIZE].sum())
    if total <= 0:
        raise ValueError("Tổng kích thước cụm phải > 0")

    fig, ax = plt.subplots(figsize=(12, max(5.5, len(data) * 0.5)))
    colors = sns.color_palette("viridis", n_colors=len(data))
    y_labels = [f"Cụm {int(cid)}" for cid in data[COL_CLUSTER_ID]]

    bars = ax.barh(y_labels, data[COL_CLUSTER_SIZE].astype(int), color=colors)
    ax.invert_yaxis()

    labels = [f"{int(size):,} ({size / total:.1%})" for size in data[COL_CLUSTER_SIZE]]
    ax.bar_label(bars, labels=labels, padding=6, fontsize=9)

    ax.set_title(f"Phân bố kích thước và tỷ lệ câu hỏi giữa các cụm (N = {total:,})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Số lượng câu hỏi")
    ax.set_ylabel("Mã cụm")
    ax.margins(x=0.22)

    fig.tight_layout()
    return save_figure(fig, output_dir, "fig_cluster_sizes.png")


def plot_tag_heatmap(
    tags: pd.DataFrame,
    output_dir: str | Path,
    top_n: int = DEFAULT_HEATMAP_TOP_TAGS,
    cluster_ids: Sequence[int] | None = None,
) -> Path:
    """Vẽ Heatmap tỷ lệ phân bố Top-N Tag phổ biến qua K cụm."""
    if top_n < 1:
        raise ValueError("top_n cho heatmap phải >= 1")
    if tags.empty:
        raise ValueError("Không có dữ liệu tag để vẽ heatmap")

    selected_tags = tags.groupby(COL_TAG)[COL_TAG_COUNT].sum().nlargest(int(top_n)).index.tolist()
    data = tags[tags[COL_TAG].isin(selected_tags)]

    matrix = data.pivot_table(
        index=COL_CLUSTER_ID,
        columns=COL_TAG,
        values=COL_TAG_RATIO_IN_CLUSTER,
        aggfunc="max",
    )

    if cluster_ids is not None:
        row_index = sorted({int(c) for c in cluster_ids})
    else:
        row_index = sorted(int(c) for c in tags[COL_CLUSTER_ID].unique())

    matrix = matrix.reindex(index=row_index, columns=selected_tags)

    fig, ax = plt.subplots(figsize=(max(11, len(selected_tags) * 0.9), max(6, len(matrix) * 0.55)))
    sns.heatmap(
        matrix * 100,
        cmap="Blues",
        annot=True,
        fmt=".1f",
        mask=matrix.isna(),
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Tỷ lệ xuất hiện trong cụm (%)"},
        ax=ax,
    )

    ax.set_title(f"Tương quan giữa các cụm chủ đề và Top-{len(selected_tags)} Tag lập trình", fontsize=12, fontweight="bold")
    ax.set_xlabel("Thẻ công nghệ (Tags)")
    ax.set_ylabel("Mã cụm")

    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    return save_figure(fig, output_dir, "fig_cluster_tag_heatmap.png")


def plot_svd_2d(exports_dir: str | Path, output_dir: str | Path) -> Path:
    """Giảm chiều 2D bằng TruncatedSVD trên mẫu vector TF-IDF thưa và vẽ scatter plot phân cụm."""
    path = Path(exports_dir) / "svd_sample.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu tệp dữ liệu SVD: {path}")

    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    if len(records) < 2:
        raise ValueError("Cần ít nhất 2 vector để giảm chiều SVD 2D")

    n_features = int(records[0]["size"])
    if n_features < 2:
        raise ValueError("TruncatedSVD 2D yêu cầu tối thiểu 2 chiều đặc trưng")

    values: list[float] = []
    indices: list[int] = []
    indptr = [0]
    labels: list[int] = []

    for record in records:
        if int(record["size"]) != n_features:
            raise ValueError("Kích thước vector trong svd_sample.jsonl không đồng nhất")

        idx = record["indices"]
        val = record["values"]
        if len(idx) != len(val):
            raise ValueError("Độ dài indices và values của vector thưa không khớp")
        if any(i < 0 or i >= n_features for i in idx):
            raise ValueError("Chỉ số đặc trưng ngoài phạm vi [0, size)")
        if not np.isfinite(val).all():
            raise ValueError("Vector chứa giá trị NaN hoặc vô cực")

        indices.extend(idx)
        values.extend(val)
        indptr.append(len(values))
        labels.append(int(record[COL_CLUSTER_ID]))

    matrix = csr_matrix((values, indices, indptr), shape=(len(records), n_features), dtype=np.float64)
    svd = TruncatedSVD(n_components=2, random_state=DEFAULT_SEED)
    coordinates = svd.fit_transform(matrix)

    ordered_labels = [str(i) for i in sorted(set(labels))]
    data = pd.DataFrame(
        {
            "SVD1": coordinates[:, 0],
            "SVD2": coordinates[:, 1],
            COL_CLUSTER_ID: [str(label) for label in labels],
        }
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.scatterplot(
        data=data,
        x="SVD1",
        y="SVD2",
        hue=COL_CLUSTER_ID,
        hue_order=ordered_labels,
        palette=sns.color_palette("tab20", n_colors=len(ordered_labels)),
        alpha=0.65,
        s=25,
        linewidth=0,
        ax=ax,
    )

    explained = float(svd.explained_variance_ratio_.sum() * 100)
    ax.set_title(
        f"Phân tán 2D các cụm câu hỏi bằng TruncatedSVD\n"
        f"Số mẫu N = {len(records):,} | Tổng phương sai giải thích = {explained:.2f}%",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Thành phần SVD 1")
    ax.set_ylabel("Thành phần SVD 2")
    ax.legend(title="Mã cụm", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.tight_layout()
    return save_figure(fig, output_dir, "fig_svd_2d.png")


def escape_markdown(value: object) -> str:
    """Làm sạch ký tự đặc biệt để hiển thị an toàn trong bảng Markdown."""
    return (
        str(value)
        .replace("|", r"\|")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def build_cluster_profiles(
    terms: pd.DataFrame,
    tags: pd.DataFrame,
    questions: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Tổng hợp bảng hồ sơ K cụm ra cluster_profiles.csv và cluster_profiles.md."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = int(terms[COL_CLUSTER_SIZE].sum())
    if total <= 0:
        raise ValueError("Tổng kích thước cụm không hợp lệ")

    records: list[dict[str, object]] = []
    for _, row in terms.sort_values(COL_CLUSTER_ID).iterrows():
        cluster_id = int(row[COL_CLUSTER_ID])
        cluster_size = int(row[COL_CLUSTER_SIZE])

        cluster_tags = tags[tags[COL_CLUSTER_ID] == cluster_id].sort_values(COL_RANK).head(5)
        cluster_questions = questions[questions[COL_CLUSTER_ID] == cluster_id].sort_values(COL_RANK).head(3)

        raw_terms = row[COL_TOP_TERMS]
        terms_seq = list(raw_terms) if isinstance(raw_terms, (list, tuple, np.ndarray)) else []
        top_10_terms = ", ".join(str(x) for x in terms_seq[:10])
        top_5_tags = ", ".join(cluster_tags[COL_TAG].astype(str))
        sample_titles = " / ".join(cluster_questions[COL_TITLE].astype(str))

        records.append(
            {
                "cluster_id": cluster_id,
                "cluster_size": cluster_size,
                "pct": round(cluster_size / total * 100, 2),
                "top_10_terms": top_10_terms,
                "top_5_tags": top_5_tags,
                "sample_titles": sample_titles,
            }
        )

    profiles = pd.DataFrame(records)
    profiles.to_csv(out_dir / "cluster_profiles.csv", index=False, encoding="utf-8-sig")

    with open(out_dir / "cluster_profiles.md", "w", encoding="utf-8") as file:
        file.write("# Hồ sơ chi tiết các cụm chủ đề\n\n")
        file.write("| Mã cụm | Số câu hỏi | Tỷ lệ (%) | Top-10 từ khóa TF-IDF | Top-5 Tags | Câu hỏi đại diện |\n")
        file.write("|---|---:|---:|---|---|---|\n")
        for record in records:
            line = " | ".join(escape_markdown(value) for value in record.values())
            file.write(f"| {line} |\n")

    print(f"[OK] Đã lưu {out_dir / 'cluster_profiles.csv'}")
    print(f"[OK] Đã lưu {out_dir / 'cluster_profiles.md'}")
    return profiles


def export_evaluation(metrics: pd.DataFrame, external: dict, output_dir: str | Path) -> None:
    """Xuất bảng so sánh thuật toán (algorithm_comparison.csv) và chỉ số đánh giá ngoài (evaluation_summary.csv)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics.sort_values([COL_EXPERIMENT, COL_K]).to_csv(
        out_dir / "algorithm_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    descriptions = {
        "n_single_label_eval": "Số câu hỏi tập đơn nhãn tham chiếu",
        "top_tags_used": "Danh sách tag tham chiếu sử dụng",
        "purity": "Độ tinh khiết cụm (Purity)",
        "nmi": "Thông tin tương hỗ chuẩn hóa (NMI)",
        "ari": "Chỉ số Rand hiệu chỉnh (ARI)",
        "v_measure": "Chỉ số V-measure",
    }

    missing = set(descriptions) - set(external)
    if missing:
        raise ValueError(f"Thiếu chỉ số trong external_eval_metrics.json: {sorted(missing)}")

    rows = []
    for name, description in descriptions.items():
        val = external[name]
        if isinstance(val, (list, tuple)):
            val = ", ".join(str(item) for item in val)
        rows.append({"metric": name, "value": val, "description": description})

    pd.DataFrame(rows).to_csv(out_dir / "evaluation_summary.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] Đã lưu {out_dir / 'algorithm_comparison.csv'}")
    print(f"[OK] Đã lưu {out_dir / 'evaluation_summary.csv'}")


def main(argv: Sequence[str] | None = None) -> None:
    """Điểm vào CLI cho toàn bộ Stage 5."""
    args = parse_args(argv)

    print("=" * 50)
    print("STAGE 5 - TRỰC QUAN HÓA & BẢNG BÁO CÁO")
    print("=" * 50)

    metrics, terms, tags, questions, external = load_data(args.exports_dir)
    if not (Path(args.exports_dir) / "svd_sample.jsonl").is_file():
        raise FileNotFoundError("Thiếu svd_sample.jsonl. Hãy chạy scripts/export_results_from_hdfs.sh trước.")

    plot_elbow_silhouette(metrics, args.figures_dir)
    plot_cluster_sizes(terms, args.figures_dir)
    plot_tag_heatmap(
        tags,
        args.figures_dir,
        top_n=args.top_tags_heatmap,
        cluster_ids=terms[COL_CLUSTER_ID].tolist(),
    )
    plot_svd_2d(args.exports_dir, args.figures_dir)

    build_cluster_profiles(terms, tags, questions, args.tables_dir)
    export_evaluation(metrics, external, args.tables_dir)

    print("=" * 50)
    print("STAGE 5 HOÀN TẤT THÀNH CÔNG")
    print(f"Biểu đồ: {args.figures_dir}")
    print(f"Bảng   : {args.tables_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
