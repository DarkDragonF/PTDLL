"""Stage 3 (Spark MLlib trên YARN - TV3): CountVectorizer + IDF + Normalizer(L2) + KMeans(k-means||, cosine).

Đầu vào: /stacksample/processed/questions_clean.parquet
Đầu ra : /stacksample/features/tfidf_features.parquet
         /stacksample/models/{cv_model, idf_model, kmeans_k{K}}
         /stacksample/results/{cluster_assignments.parquet, metrics_summary.csv, cluster_top_terms.parquet}
"""

import argparse
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import (
    COL_ID, COL_TITLE, COL_TOKENS, COL_RAW_FEATURES, COL_TFIDF_RAW, COL_FEATURES,
    COL_CLUSTER_ID, COL_DIST_TO_CENTROID, COL_CLUSTER_SIZE, COL_TOP_TERMS,
    COL_TOP_WEIGHTS, COL_EXPERIMENT, COL_K, COL_TRAINING_COST,
    COL_SILHOUETTE_COSINE, COL_RUNTIME_SEC,
    HDFS_CV_MODEL,
    HDFS_IDF_MODEL,
    hdfs_kmeans_model_path,
    DEFAULT_BEST_K,
    DEFAULT_K_LIST,
    DEFAULT_MAX_DF,
    DEFAULT_MIN_DF,
    DEFAULT_SEED,
    DEFAULT_VOCAB_SIZE,
    HDFS_CLUSTER_ASSIGNMENTS_PARQUET,
    HDFS_CLUSTER_TOP_TERMS_PARQUET,
    HDFS_FEATURES_TFIDF_PARQUET,
    HDFS_METRICS_SUMMARY_CSV,
    HDFS_PROCESSED_CLEAN_PARQUET,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: TF-IDF & K-Means trên Spark MLlib")
    parser.add_argument("--input", default=HDFS_PROCESSED_CLEAN_PARQUET)
    parser.add_argument("--k-list", default=",".join(map(str, DEFAULT_K_LIST)))
    parser.add_argument("--best-k", type=int, default=DEFAULT_BEST_K)
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--min-df", type=float, default=DEFAULT_MIN_DF)
    parser.add_argument("--max-df", type=float, default=DEFAULT_MAX_DF)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-iter", type=int, default=30)
    return parser.parse_args()


def candidate_ks(value, best_k):
    ks = [int(item) for item in value.split(",")]
    if min(ks + [best_k]) < 2:
        raise ValueError("K phải từ 2 trở lên")
    return list(dict.fromkeys(ks + [best_k]))


def top_terms(centers, vocabulary, sizes, limit=10):
    """Mỗi cụm có một dòng, kể cả khi không có trọng số dương."""
    for cluster, center in enumerate(centers):
        ranked = sorted(range(len(center)), key=center.__getitem__, reverse=True)
        indices = [i for i in ranked[:limit] if center[i] > 0]
        yield (cluster, int(sizes[cluster]), [vocabulary[i] for i in indices],
               [float(center[i]) for i in indices])


def cosine_distance(vector, center):
    denom = float(vector.norm(2) * center.norm(2))
    if denom == 0.0:
        return 1.0
    similarity = float(vector.dot(center)) / denom
    return 1.0 - max(-1.0, min(1.0, similarity))


def run(spark, args):
    from pyspark.ml.clustering import BisectingKMeans, KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator
    from pyspark.ml.feature import CountVectorizer, IDF, Normalizer
    from pyspark.ml.linalg import Vectors
    from pyspark.sql import functions as F

    from pyspark.sql.types import (
        ArrayType, DoubleType, IntegerType, LongType, StringType, StructField, StructType,
    )

    metrics_schema = StructType([
        StructField(COL_EXPERIMENT, StringType()),
        StructField(COL_K, IntegerType()),
        StructField(COL_TRAINING_COST, DoubleType()),
        StructField(COL_SILHOUETTE_COSINE, DoubleType()),
        StructField(COL_RUNTIME_SEC, DoubleType()),
    ])
    terms_schema = StructType([
        StructField(COL_CLUSTER_ID, IntegerType()),
        StructField(COL_CLUSTER_SIZE, LongType()),
        StructField(COL_TOP_TERMS, ArrayType(StringType())),
        StructField(COL_TOP_WEIGHTS, ArrayType(DoubleType())),
    ])
    ks = candidate_ks(args.k_list, args.best_k)
    questions = spark.read.parquet(args.input).select(COL_ID, COL_TITLE, COL_TOKENS)
    cv = CountVectorizer(
        inputCol=COL_TOKENS, outputCol=COL_RAW_FEATURES, vocabSize=args.vocab_size,
        minDF=args.min_df, maxDF=args.max_df,
    ).fit(questions)
    if not cv.vocabulary:
        raise ValueError("Không còn từ nào sau khi lọc minDF và maxDF")
    counts = cv.transform(questions)
    idf = IDF(
        inputCol=COL_RAW_FEATURES, outputCol=COL_TFIDF_RAW,
        minDocFreq=int(args.min_df) if args.min_df >= 1.0 else 0,
    ).fit(counts)
    normalized = Normalizer(inputCol=COL_TFIDF_RAW, outputCol=COL_FEATURES, p=2.0)

    # Cosine is undefined for documents with no surviving TF-IDF weights.
    nonzero = F.udf(lambda v: v.numNonzeros() > 0, "boolean")
    full = (normalized.transform(idf.transform(counts))
            .filter(nonzero(COL_FEATURES))
            .select(COL_ID, COL_TITLE, COL_TOKENS, COL_RAW_FEATURES, COL_TFIDF_RAW, COL_FEATURES))
    full.write.mode("overwrite").parquet(HDFS_FEATURES_TFIDF_PARQUET)
    # Đọc lại ba cột cần dùng để tránh tính TF-IDF lần hai.
    features = (spark.read.parquet(HDFS_FEATURES_TFIDF_PARQUET)
                .select(COL_ID, COL_TITLE, COL_FEATURES).cache())
    try:
        evaluator = ClusteringEvaluator(
            featuresCol=COL_FEATURES, predictionCol=COL_CLUSTER_ID,
            metricName="silhouette", distanceMeasure="cosine",
        )
        metrics = []
        if features.count() < max(ks):
            raise ValueError("Số văn bản có vector khác 0 phải ít nhất bằng K lớn nhất")
        selected = None
        for algorithm, k in [("KMeans", k) for k in ks] + [("BisectingKMeans", args.best_k)]:
            started = time.perf_counter()
            options = dict(k=k, seed=args.seed, maxIter=args.max_iter,
                           featuresCol=COL_FEATURES, distanceMeasure="cosine",
                           predictionCol=COL_CLUSTER_ID)
            estimator = (KMeans(initMode="k-means||", **options)
                         if algorithm == "KMeans" else BisectingKMeans(**options))
            model = estimator.fit(features)
            if len(model.clusterCenters()) != k:
                raise ValueError(f"{algorithm} không thể tạo đủ {k} cụm")
            score = evaluator.evaluate(model.transform(features))
            cost = float(model.summary.trainingCost)
            elapsed = round(time.perf_counter() - started, 3)
            metrics.append((algorithm, k, cost, float(score), elapsed))
            print(f"{algorithm} k={k} cost={cost} silhouette={score} runtime_sec={elapsed:.3f}")
            if algorithm == "KMeans" and k == args.best_k:
                selected = model

        centers = [Vectors.dense(c) for c in selected.clusterCenters()]
        shared = spark.sparkContext.broadcast(centers)
        distance = F.udf(lambda v, i: cosine_distance(v, shared.value[i]), "double")
        try:
            assignments = selected.transform(features).withColumn(
                COL_DIST_TO_CENTROID, distance(COL_FEATURES, COL_CLUSTER_ID)
            )
            assignments.select(
                COL_ID, COL_TITLE, COL_CLUSTER_ID, COL_DIST_TO_CENTROID
            ).write.mode("overwrite").parquet(HDFS_CLUSTER_ASSIGNMENTS_PARQUET)
        finally:
            shared.destroy()

        terms = spark.createDataFrame(
            list(top_terms(centers, cv.vocabulary, selected.summary.clusterSizes)),
            terms_schema,
        )
        terms.write.mode("overwrite").parquet(HDFS_CLUSTER_TOP_TERMS_PARQUET)
        cv.write().overwrite().save(HDFS_CV_MODEL)
        idf.write().overwrite().save(HDFS_IDF_MODEL)
        selected.write().overwrite().save(hdfs_kmeans_model_path(args.best_k))
        summary = spark.createDataFrame(metrics, metrics_schema)
        # One CSV part keeps a single header when exported with hdfs dfs -getmerge.
        summary.coalesce(1).write.mode("overwrite").csv(HDFS_METRICS_SUMMARY_CSV, header=True)
    finally:
        features.unpersist()


def main():
    from pyspark.sql import SparkSession

    args = parse_args()
    spark = SparkSession.builder.appName("StackSample-TFIDF-KMeans").getOrCreate()
    try:
        run(spark, args)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
