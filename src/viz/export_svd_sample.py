"""Stage 5 (TV5): Trích xuất mẫu vector TF-IDF thưa từ HDFS phục vụ vẽ biểu đồ TruncatedSVD 2D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import (
    COL_CLUSTER_ID,
    COL_FEATURES,
    COL_ID,
    DEFAULT_SEED,
    HDFS_CLUSTER_ASSIGNMENTS_PARQUET,
    HDFS_FEATURES_TFIDF_PARQUET,
    LOCAL_OUTPUTS_EXPORTS_DIR,
)

DEFAULT_SVD_SAMPLE_SIZE = 5000


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho bước trích mẫu vector TF-IDF."""
    parser = argparse.ArgumentParser(description="Export sparse TF-IDF sample for SVD 2D")
    parser.add_argument("--features", default=HDFS_FEATURES_TFIDF_PARQUET)
    parser.add_argument("--assignments", default=HDFS_CLUSTER_ASSIGNMENTS_PARQUET)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SVD_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=f"{LOCAL_OUTPUTS_EXPORTS_DIR}/svd_sample.jsonl")
    return parser.parse_args(argv)


def export_svd_sample(
    spark,
    features_path: str,
    assignments_path: str,
    output_path: str | Path,
    sample_size: int = DEFAULT_SVD_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> int:
    """Lấy mẫu cố định theo xxhash64, nối nhãn cụm theo id và ghi ra JSONL dạng thưa."""
    from pyspark.ml.linalg import SparseVector
    from pyspark.sql import functions as F

    if sample_size < 2:
        raise ValueError("sample_size phải >= 2")

    features = spark.read.parquet(features_path).select(COL_ID, COL_FEATURES)
    assignments = spark.read.parquet(assignments_path).select(COL_ID, COL_CLUSTER_ID)
    joined = features.join(assignments, on=COL_ID, how="inner")

    sample = joined.orderBy(
        F.xxhash64(F.col(COL_ID), F.lit(int(seed))),
        F.col(COL_ID),
    ).limit(int(sample_size))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    count = 0

    try:
        with temporary.open("w", encoding="utf-8") as stream:
            for row in sample.toLocalIterator():
                vector = row[COL_FEATURES]
                if isinstance(vector, SparseVector):
                    indices = vector.indices.tolist()
                    values = vector.values.tolist()
                else:
                    array = vector.toArray()
                    nonzero = np.flatnonzero(array)
                    indices = nonzero.tolist()
                    values = array[nonzero].tolist()

                record = {
                    "id": int(row[COL_ID]),
                    "cluster_id": int(row[COL_CLUSTER_ID]),
                    "size": int(vector.size),
                    "indices": indices,
                    "values": values,
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                count += 1

        if count < 2:
            raise ValueError("Không đủ vector (>= 2) để trực quan hóa SVD")

        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"[OK] Đã xuất {count} vector thưa -> {output}")
    return count


def main(argv: Sequence[str] | None = None) -> None:
    """Điểm vào CLI để trích mẫu vector TF-IDF cho Stage 5."""
    from pyspark.sql import SparkSession

    args = parse_args(argv)
    if args.sample_size < 2:
        raise ValueError("sample_size phải >= 2")

    spark = SparkSession.builder.appName("Stage5_Export_SVD_Sample").getOrCreate()
    try:
        export_svd_sample(
            spark=spark,
            features_path=args.features,
            assignments_path=args.assignments,
            output_path=args.output,
            sample_size=args.sample_size,
            seed=args.seed,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
