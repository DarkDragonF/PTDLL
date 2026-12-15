"""Stage 3 (Spark MLlib trên YARN - TV3): CountVectorizer + IDF + Normalizer(L2) + KMeans(k-means||, cosine).

Đầu vào: /stacksample/processed/questions_clean.parquet
Đầu ra : /stacksample/features/tfidf_features.parquet
         /stacksample/models/{cv_model, idf_model, kmeans_k{K}}
         /stacksample/results/{cluster_assignments.parquet, metrics_summary.csv, cluster_top_terms.parquet}
"""

import argparse
from src.common.paths import (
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
    return parser.parse_args()


def candidate_ks(value, best_k):
    ks = [int(item) for item in value.split(",")]
    if min(ks + [best_k]) < 2:
        raise ValueError("K phải từ 2 trở lên")
    return list(dict.fromkeys(ks + [best_k]))


def top_terms(centers, vocabulary, limit=10):
    for cluster, center in enumerate(centers):
        indices = sorted(range(len(center)), key=center.__getitem__, reverse=True)
        for rank, index in enumerate(indices[:limit], 1):
            if center[index] > 0:
                yield cluster, rank, vocabulary[index], float(center[index])


def cosine_distance(vector, center):
    similarity = float(vector.dot(center)) / (vector.norm(2) * center.norm(2))
    return float(1 - max(-1.0, min(1.0, similarity)))


def run(spark, args):
    from pyspark.ml.clustering import BisectingKMeans, KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator
    from pyspark.ml.feature import CountVectorizer, IDF, Normalizer
    from pyspark.ml.linalg import Vectors
    from pyspark.sql import functions as F

    ks = candidate_ks(args.k_list, args.best_k)
    questions = spark.read.parquet(args.input).select("id", "title", "tokens")
    cv = CountVectorizer(
        inputCol="tokens", outputCol="raw_features", vocabSize=args.vocab_size,
        minDF=args.min_df, maxDF=args.max_df,
    ).fit(questions)
    if not cv.vocabulary:
        raise ValueError("Không còn từ nào sau khi lọc minDF và maxDF")
    counts = cv.transform(questions)
    idf = IDF(inputCol="raw_features", outputCol="tfidf_raw").fit(counts)
    normalized = Normalizer(inputCol="tfidf_raw", outputCol="features", p=2.0)

    # Cosine is undefined for documents with no surviving TF-IDF weights.
    nonzero = F.udf(lambda v: v.numNonzeros() > 0, "boolean")
    features = (normalized.transform(idf.transform(counts))
                .select("id", "title", "features")
                .filter(nonzero("features")).cache())
    evaluator = ClusteringEvaluator(
        predictionCol="cluster_id", metricName="silhouette", distanceMeasure="cosine"
    )
    metrics = []
    try:
        if features.count() < max(ks):
            raise ValueError("Số văn bản có vector khác 0 phải ít nhất bằng K lớn nhất")
        selected = None
        for algorithm, k in [("KMeans", k) for k in ks] + [("BisectingKMeans", args.best_k)]:
            options = dict(k=k, seed=args.seed, distanceMeasure="cosine", predictionCol="cluster_id")
            estimator = (KMeans(initMode="k-means||", **options)
                         if algorithm == "KMeans" else BisectingKMeans(**options))
            model = estimator.fit(features)
            if len(model.clusterCenters()) != k:
                raise ValueError(f"{algorithm} không thể tạo đủ {k} cụm")
            score = evaluator.evaluate(model.transform(features))
            metrics.append((algorithm, k, float(model.summary.trainingCost), float(score)))
            if algorithm == "KMeans" and k == args.best_k:
                selected = model

        centers = [Vectors.dense(c) for c in selected.clusterCenters()]
        shared = spark.sparkContext.broadcast(centers)
        distance = F.udf(lambda v, i: cosine_distance(v, shared.value[i]), "double")
        try:
            assignments = selected.transform(features).withColumn(
                "dist_to_centroid", distance("features", "cluster_id")
            )
            assignments.drop("features").write.mode("overwrite").parquet(HDFS_CLUSTER_ASSIGNMENTS_PARQUET)
        finally:
            shared.destroy()

        terms = spark.createDataFrame(
            list(top_terms(centers, cv.vocabulary)),
            "cluster_id int, rank int, term string, weight double",
        )
        terms.write.mode("overwrite").parquet(HDFS_CLUSTER_TOP_TERMS_PARQUET)
        features.write.mode("overwrite").parquet(HDFS_FEATURES_TFIDF_PARQUET)
        cv.write().overwrite().save(HDFS_CV_MODEL)
        idf.write().overwrite().save(HDFS_IDF_MODEL)
        selected.write().overwrite().save(hdfs_kmeans_model_path(args.best_k))
        summary = spark.createDataFrame(
            metrics, "algorithm string, k int, training_cost double, silhouette double"
        )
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
