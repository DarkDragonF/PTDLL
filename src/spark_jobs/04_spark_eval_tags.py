"""Stage 4 (Spark trên YARN - TV4): Hậu kiểm cụm với Tags.csv (Distributed Join, không rò rỉ nhãn).

Đầu vào:
  - /stacksample/results/cluster_assignments.parquet
  - /stacksample/raw/Tags.csv
Đầu ra:
  - /stacksample/results/cluster_top_tags.parquet
  - /stacksample/results/cluster_sample_questions.parquet
  - /stacksample/results/external_eval_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType, IntegerType, LongType, StringType
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import (
    COL_CLUSTER_ID,
    COL_CLUSTER_SIZE,
    COL_DIST_TO_CENTROID,
    COL_ID,
    COL_RANK,
    COL_TAG,
    COL_TAG_COUNT,
    COL_TAG_RATIO_IN_CLUSTER,
    COL_TAGS,
    COL_TITLE,
    DEFAULT_BEST_K,
    HDFS_CLUSTER_ASSIGNMENTS_PARQUET,
    HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET,
    HDFS_CLUSTER_TOP_TAGS_PARQUET,
    HDFS_EXTERNAL_EVAL_JSON,
    HDFS_RAW_TAGS_CSV,
)

DEFAULT_TOP_N_TAGS = 10
DEFAULT_TOP_N_QUESTIONS = 3
DEFAULT_PROXY_TAGS: tuple[str, ...] = (
    "python",
    "java",
    "javascript",
    "c#",
    "php",
    "android",
    "c++",
    "sql",
    "ios",
    "r",
    "html",
    "css",
)


def parse_proxy_tags(raw_tags: str) -> list[str]:
    """Chuẩn hóa danh sách tag tham chiếu (lowercase, loại trùng, giữ nguyên thứ tự)."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_tags.split(","):
        tag = item.strip().lower()
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    if not cleaned:
        raise ValueError("Danh sách --proxy-tags không được rỗng.")
    return cleaned


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 4: Đánh giá hậu kiểm phân cụm với Tags.csv trên Spark/YARN"
    )
    parser.add_argument("--assignments", default=HDFS_CLUSTER_ASSIGNMENTS_PARQUET)
    parser.add_argument("--tags", default=HDFS_RAW_TAGS_CSV)
    parser.add_argument("--best-k", type=int, default=DEFAULT_BEST_K)
    parser.add_argument("--top-tags-output", default=HDFS_CLUSTER_TOP_TAGS_PARQUET)
    parser.add_argument(
        "--sample-questions-output", default=HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET
    )
    parser.add_argument("--metrics-output", default=HDFS_EXTERNAL_EVAL_JSON)
    parser.add_argument("--top-n-tags", type=int, default=DEFAULT_TOP_N_TAGS)
    parser.add_argument("--top-n-questions", type=int, default=DEFAULT_TOP_N_QUESTIONS)
    parser.add_argument(
        "--proxy-tags",
        default=",".join(DEFAULT_PROXY_TAGS),
        help="Danh sách tag công nghệ phân tách bởi dấu phẩy dùng cho đánh giá ngoài đơn nhãn",
    )
    return parser.parse_args(argv)


def build_spark_session(app_name: str = "Stage4_StackSample_EvalTags") -> SparkSession:
    """Khởi tạo SparkSession (kế thừa cấu hình YARN từ spark-submit / spark-defaults.conf)."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def prepare_assignments(assignments_df: DataFrame) -> DataFrame:
    """Kiểm tra schema, ép kiểu chuẩn và loại bỏ bản ghi lỗi/trùng id."""
    required = {COL_ID, COL_TITLE, COL_CLUSTER_ID, COL_DIST_TO_CENTROID}
    missing = required.difference(assignments_df.columns)
    if missing:
        raise ValueError(
            f"cluster_assignments thiếu cột bắt buộc: {sorted(missing)} "
            f"(hiện có: {assignments_df.columns})"
        )

    return (
        assignments_df.select(
            F.col(COL_ID).cast(LongType()).alias(COL_ID),
            F.col(COL_TITLE).cast(StringType()).alias(COL_TITLE),
            F.col(COL_CLUSTER_ID).cast(IntegerType()).alias(COL_CLUSTER_ID),
            F.col(COL_DIST_TO_CENTROID).cast(DoubleType()).alias(COL_DIST_TO_CENTROID),
        )
        .filter(F.col(COL_ID).isNotNull() & F.col(COL_CLUSTER_ID).isNotNull())
        .dropDuplicates([COL_ID])
    )


def prepare_tags(tags_df: DataFrame) -> DataFrame:
    """Chuẩn hóa cột Id->id, Tag->tag, lọc bỏ null/rỗng/NA và loại trùng (id, tag)."""
    col_map = {name.lower(): name for name in tags_df.columns}
    if "id" not in col_map or "tag" not in col_map:
        raise ValueError(
            f"Tags.csv phải có cột Id và Tag (hiện có: {tags_df.columns})"
        )

    id_col = col_map["id"]
    tag_col = col_map["tag"]
    raw_tag = F.trim(F.col(tag_col).cast(StringType()))

    return (
        tags_df.select(
            F.col(id_col).cast(LongType()).alias(COL_ID),
            raw_tag.alias("_raw_tag"),
        )
        .filter(
            F.col(COL_ID).isNotNull()
            & F.col("_raw_tag").isNotNull()
            & (F.length(F.col("_raw_tag")) > 0)
            & (F.col("_raw_tag") != "NA")
        )
        .select(
            F.col(COL_ID),
            F.lower(F.col("_raw_tag")).alias(COL_TAG),
        )
        .dropDuplicates([COL_ID, COL_TAG])
    )


def join_assignments_with_tags(
    assignments_df: DataFrame, tags_df: DataFrame
) -> DataFrame:
    """Distributed Join giữa assignments (nhỏ, broadcast id+cluster_id) và Tags.csv (3.75M dòng)."""
    small_assignments = assignments_df.select(COL_ID, COL_CLUSTER_ID)
    return tags_df.join(F.broadcast(small_assignments), on=COL_ID, how="inner").select(
        COL_ID, COL_CLUSTER_ID, COL_TAG
    )


def compute_cluster_top_tags(
    assignments_df: DataFrame,
    joined_tags_df: DataFrame,
    top_n: int = DEFAULT_TOP_N_TAGS,
) -> DataFrame:
    """Tính Top-N tags phổ biến nhất mỗi cụm kèm tag_count, tag_ratio_in_cluster và rank."""
    cluster_sizes_df = assignments_df.groupBy(COL_CLUSTER_ID).agg(
        F.count(F.lit(1)).cast(LongType()).alias(COL_CLUSTER_SIZE)
    )

    tag_counts_df = joined_tags_df.groupBy(COL_CLUSTER_ID, COL_TAG).agg(
        F.count(F.lit(1)).cast(LongType()).alias(COL_TAG_COUNT)
    )

    rank_window = Window.partitionBy(COL_CLUSTER_ID).orderBy(
        F.desc(COL_TAG_COUNT), F.asc(COL_TAG)
    )

    return (
        tag_counts_df.join(F.broadcast(cluster_sizes_df), on=COL_CLUSTER_ID, how="inner")
        .withColumn(
            COL_TAG_RATIO_IN_CLUSTER,
            (
                F.col(COL_TAG_COUNT).cast(DoubleType())
                / F.col(COL_CLUSTER_SIZE).cast(DoubleType())
            ).cast(DoubleType()),
        )
        .withColumn(COL_RANK, F.row_number().over(rank_window).cast(IntegerType()))
        .filter(F.col(COL_RANK) <= int(top_n))
        .select(
            F.col(COL_CLUSTER_ID).cast(IntegerType()).alias(COL_CLUSTER_ID),
            F.col(COL_TAG).cast(StringType()).alias(COL_TAG),
            F.col(COL_TAG_COUNT).cast(LongType()).alias(COL_TAG_COUNT),
            F.col(COL_TAG_RATIO_IN_CLUSTER)
            .cast(DoubleType())
            .alias(COL_TAG_RATIO_IN_CLUSTER),
            F.col(COL_RANK).cast(IntegerType()).alias(COL_RANK),
        )
        .orderBy(COL_CLUSTER_ID, COL_RANK)
    )


def compute_cluster_sample_questions(
    assignments_df: DataFrame,
    joined_tags_df: DataFrame,
    top_n: int = DEFAULT_TOP_N_QUESTIONS,
) -> DataFrame:
    """Trích Top-N câu hỏi gần tâm cụm nhất (dist_to_centroid nhỏ nhất) kèm danh sách tags thật."""
    rank_window = Window.partitionBy(COL_CLUSTER_ID).orderBy(
        F.asc_nulls_last(COL_DIST_TO_CENTROID), F.asc(COL_ID)
    )

    top_questions_df = (
        assignments_df.withColumn(
            COL_RANK, F.row_number().over(rank_window).cast(IntegerType())
        )
        .filter(F.col(COL_RANK) <= int(top_n))
        .select(COL_CLUSTER_ID, COL_ID, COL_TITLE, COL_DIST_TO_CENTROID, COL_RANK)
    )

    top_ids_df = top_questions_df.select(COL_ID).distinct()
    sample_tags_df = (
        joined_tags_df.join(F.broadcast(top_ids_df), on=COL_ID, how="inner")
        .groupBy(COL_ID)
        .agg(F.sort_array(F.collect_set(COL_TAG)).alias(COL_TAGS))
    )

    empty_tags = F.array().cast(ArrayType(StringType()))

    return (
        top_questions_df.join(sample_tags_df, on=COL_ID, how="left")
        .withColumn(COL_TAGS, F.coalesce(F.col(COL_TAGS), empty_tags))
        .select(
            F.col(COL_CLUSTER_ID).cast(IntegerType()).alias(COL_CLUSTER_ID),
            F.col(COL_ID).cast(LongType()).alias(COL_ID),
            F.col(COL_TITLE).cast(StringType()).alias(COL_TITLE),
            F.col(COL_DIST_TO_CENTROID).cast(DoubleType()).alias(COL_DIST_TO_CENTROID),
            F.col(COL_TAGS).alias(COL_TAGS),
            F.col(COL_RANK).cast(IntegerType()).alias(COL_RANK),
        )
        .orderBy(COL_CLUSTER_ID, COL_RANK)
    )


def calculate_external_metrics(
    true_labels: Sequence[str],
    pred_clusters: Sequence[int],
    proxy_tags: Sequence[str],
) -> dict[str, Any]:
    """Tính Purity, NMI, ARI, V-measure trên tập con đơn nhãn tham chiếu."""
    n_samples = len(true_labels)
    if n_samples != len(pred_clusters):
        raise ValueError("true_labels và pred_clusters phải có cùng độ dài.")

    if n_samples == 0:
        return {
            "n_single_label_eval": 0,
            "top_tags_used": list(proxy_tags),
            "purity": None,
            "nmi": None,
            "ari": None,
            "v_measure": None,
        }

    cm = contingency_matrix(true_labels, pred_clusters)
    purity = float(np.sum(np.amax(cm, axis=0)) / np.sum(cm))
    nmi = float(normalized_mutual_info_score(true_labels, pred_clusters))
    ari = float(adjusted_rand_score(true_labels, pred_clusters))
    v_measure = float(v_measure_score(true_labels, pred_clusters))

    return {
        "n_single_label_eval": int(n_samples),
        "top_tags_used": list(proxy_tags),
        "purity": round(purity, 6),
        "nmi": round(nmi, 6),
        "ari": round(ari, 6),
        "v_measure": round(v_measure, 6),
    }


def compute_external_eval_metrics(
    joined_tags_df: DataFrame,
    proxy_tags: Sequence[str],
) -> dict[str, Any]:
    """Lọc tập con câu hỏi chứa đúng 1 tag trong proxy_tags rồi tính Purity/NMI/ARI/V-measure."""
    proxy_list = list(proxy_tags)

    single_label_df = (
        joined_tags_df.filter(F.col(COL_TAG).isin(proxy_list))
        .groupBy(COL_ID, COL_CLUSTER_ID)
        .agg(
            F.countDistinct(COL_TAG).alias("matched_tag_count"),
            F.first(COL_TAG).alias("true_tag"),
        )
        .filter(F.col("matched_tag_count") == 1)
        .select(COL_CLUSTER_ID, "true_tag")
    )

    eval_pdf = single_label_df.toPandas()
    if eval_pdf.empty:
        return calculate_external_metrics([], [], proxy_list)

    return calculate_external_metrics(
        true_labels=eval_pdf["true_tag"].astype(str).tolist(),
        pred_clusters=eval_pdf[COL_CLUSTER_ID].astype(int).tolist(),
        proxy_tags=proxy_list,
    )


def write_json_file(
    spark: SparkSession, output_path: str, payload: dict[str, Any]
) -> None:
    """Ghi một tệp JSON duy nhất lên HDFS (hoặc filesystem cục bộ) qua Hadoop FileSystem API."""
    json_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    hadoop_conf = spark._jsc.hadoopConfiguration()
    jvm = spark._jvm
    fs_path = jvm.org.apache.hadoop.fs.Path(output_path)
    fs = fs_path.getFileSystem(hadoop_conf)

    parent = fs_path.getParent()
    if parent is not None and not fs.exists(parent):
        fs.mkdirs(parent)

    if fs.exists(fs_path) and fs.isDirectory(fs_path):
        fs.delete(fs_path, True)

    out_stream = fs.create(fs_path, True)
    try:
        out_stream.write(json_bytes)
    finally:
        out_stream.close()


def run_stage4(
    spark: SparkSession,
    assignments_path: str,
    tags_path: str,
    top_tags_output: str,
    sample_questions_output: str,
    metrics_output: str,
    best_k: int = DEFAULT_BEST_K,
    top_n_tags: int = DEFAULT_TOP_N_TAGS,
    top_n_questions: int = DEFAULT_TOP_N_QUESTIONS,
    proxy_tags: Sequence[str] = DEFAULT_PROXY_TAGS,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline hậu kiểm Stage 4 và ghi 3 đầu ra chuẩn lên HDFS."""
    t_start = time.perf_counter()

    raw_assignments_df = spark.read.parquet(assignments_path)
    raw_tags_df = spark.read.option("header", True).csv(tags_path)

    assignments_df: DataFrame | None = None
    joined_tags_df: DataFrame | None = None
    try:
        assignments_df = prepare_assignments(raw_assignments_df).cache()
        tags_df = prepare_tags(raw_tags_df)

        n_questions = assignments_df.count()
        n_clusters = assignments_df.select(COL_CLUSTER_ID).distinct().count()
        print(
            f"[Stage 4] Loaded assignments: {n_questions:,} questions across "
            f"{n_clusters} clusters (best_k={best_k})"
        )
        if n_clusters != best_k:
            print(
                f"[Stage 4][WARN] Số cụm thực tế ({n_clusters}) khác --best-k ({best_k})"
            )

        joined_tags_df = join_assignments_with_tags(assignments_df, tags_df).cache()
        n_joined = joined_tags_df.count()
        print(
            f"[Stage 4] Distributed Join completed: {n_joined:,} (question, tag) pairs"
        )

        top_tags_df = compute_cluster_top_tags(
            assignments_df=assignments_df,
            joined_tags_df=joined_tags_df,
            top_n=top_n_tags,
        )
        top_tags_df.write.mode("overwrite").parquet(top_tags_output)
        print(f"[Stage 4] Wrote cluster_top_tags -> {top_tags_output}")

        sample_questions_df = compute_cluster_sample_questions(
            assignments_df=assignments_df,
            joined_tags_df=joined_tags_df,
            top_n=top_n_questions,
        )
        sample_questions_df.write.mode("overwrite").parquet(sample_questions_output)
        print(f"[Stage 4] Wrote cluster_sample_questions -> {sample_questions_output}")

        metrics = compute_external_eval_metrics(
            joined_tags_df=joined_tags_df,
            proxy_tags=proxy_tags,
        )
        write_json_file(spark, metrics_output, metrics)
        print(f"[Stage 4] Wrote external_eval_metrics -> {metrics_output}")
    finally:
        if joined_tags_df is not None:
            joined_tags_df.unpersist()
        if assignments_df is not None:
            assignments_df.unpersist()

    elapsed = time.perf_counter() - t_start
    print(
        f"[Stage 4] Done in {elapsed:.2f}s | n_single_label_eval={metrics['n_single_label_eval']:,} "
        f"| purity={metrics['purity']} | nmi={metrics['nmi']} "
        f"| ari={metrics['ari']} | v_measure={metrics['v_measure']}"
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    proxy_tags = parse_proxy_tags(args.proxy_tags)

    spark = build_spark_session()
    try:
        run_stage4(
            spark=spark,
            assignments_path=args.assignments,
            tags_path=args.tags,
            top_tags_output=args.top_tags_output,
            sample_questions_output=args.sample_questions_output,
            metrics_output=args.metrics_output,
            best_k=args.best_k,
            top_n_tags=args.top_n_tags,
            top_n_questions=args.top_n_questions,
            proxy_tags=proxy_tags,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
