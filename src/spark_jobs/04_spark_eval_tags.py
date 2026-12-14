"""Stage 4 (Spark trên YARN - TV4): Hậu kiểm cụm với Tags.csv (Distributed Join, không rò rỉ nhãn).

Đầu vào: /stacksample/results/cluster_assignments.parquet, /stacksample/raw/Tags.csv
Đầu ra : /stacksample/results/cluster_top_tags.parquet
         /stacksample/results/cluster_sample_questions.parquet
         /stacksample/results/external_eval_metrics.json
"""

import argparse
from src.common.paths import (
    DEFAULT_BEST_K,
    HDFS_CLUSTER_ASSIGNMENTS_PARQUET,
    HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET,
    HDFS_CLUSTER_TOP_TAGS_PARQUET,
    HDFS_EXTERNAL_EVAL_JSON,
    HDFS_RAW_TAGS_CSV,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: Đánh giá hậu kiểm với Tags.csv trên Spark")
    parser.add_argument("--assignments", default=HDFS_CLUSTER_ASSIGNMENTS_PARQUET)
    parser.add_argument("--tags", default=HDFS_RAW_TAGS_CSV)
    parser.add_argument("--best-k", type=int, default=DEFAULT_BEST_K)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO (TV4):
    # 1. Đọc cluster_assignments.parquet và Tags.csv (chuẩn hóa Id->id, Tag->tag, lọc NA/null)
    # 2. Join theo id -> tính Top-10 Tags mỗi cụm -> ghi HDFS_CLUSTER_TOP_TAGS_PARQUET
    # 3. Lấy Top-3 câu hỏi có dist_to_centroid nhỏ nhất mỗi cụm -> ghi HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET
    # 4. Lọc tập con đơn nhãn thuộc Top-12 tag công nghệ phổ biến -> tính Purity, NMI, ARI, V-measure
    #    -> ghi HDFS_EXTERNAL_EVAL_JSON
    _ = (
        HDFS_CLUSTER_TOP_TAGS_PARQUET,
        HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET,
        HDFS_EXTERNAL_EVAL_JSON,
    )
    raise NotImplementedError(f"TV4 cần cài đặt Stage 4 (assignments={args.assignments}, tags={args.tags})")


if __name__ == "__main__":
    main()
