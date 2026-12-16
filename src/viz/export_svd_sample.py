
"""Export sparse TF-IDF vectors for Stage 5 visualization."""

import argparse
import json
from pathlib import Path

import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.linalg import SparseVector


def main():
    parser = argparse.ArgumentParser(
        description="Export TF-IDF sample for SVD"
    )

    parser.add_argument(
        "--sample-size", type=int, default=3000
    )

    parser.add_argument(
        "--output",
        default="/workspace/outputs/hdfs_exports/svd_sample.jsonl"
    )

    args = parser.parse_args()

    if args.sample_size < 2:
        raise ValueError("Sample size must be >= 2")

    spark = (
        SparkSession.builder
        .appName("Stage5_Export_SVD_Sample")
        .getOrCreate()
    )

    try:
        features = spark.read.parquet(
            "/stacksample/features/tfidf_features.parquet"
        ).select("id", "features")

        assignments = spark.read.parquet(
            "/stacksample/results/cluster_assignments.parquet"
        ).select("id", "cluster_id")

        joined = features.join(
            assignments, on="id", how="inner"
        )

        sample = (
            joined.orderBy(
                F.xxhash64(F.col("id"), F.lit(42)),
                F.col("id")
            )
            .limit(args.sample_size)
        )

        output = Path(args.output)
        output.parent.mkdir(
            parents=True, exist_ok=True
        )

        temporary = output.with_suffix(".tmp")
        count = 0

        try:
            with temporary.open(
                "w", encoding="utf-8"
            ) as file:

                for row in sample.toLocalIterator():
                    vector = row["features"]

                    if isinstance(vector, SparseVector):
                        indices = vector.indices.tolist()
                        values = vector.values.tolist()
                    else:
                        array = vector.toArray()
                        nonzero = np.flatnonzero(array)

                        indices = nonzero.tolist()
                        values = array[nonzero].tolist()

                    record = {
                        "id": row["id"],
                        "cluster_id": int(row["cluster_id"]),
                        "size": int(vector.size),
                        "indices": indices,
                        "values": values
                    }

                    file.write(
                        json.dumps(record, allow_nan=False)
                        + "\n"
                    )

                    count += 1

            if count < 2:
                raise ValueError(
                    "Not enough vectors for visualization"
                )

            temporary.replace(output)

        finally:
            temporary.unlink(missing_ok=True)

        print(f"[OK] Exported {count} vectors")
        print(f"[OK] Output: {output}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
