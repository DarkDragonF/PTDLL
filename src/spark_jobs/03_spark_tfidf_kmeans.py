"""Stage 3 (Spark MLlib trên YARN - TV3): CountVectorizer + IDF + Normalizer(L2) + KMeans(k-means||, cosine).

Đầu vào: /stacksample/processed/questions_clean.parquet
Đầu ra : /stacksample/features/tfidf_features.parquet
         /stacksample/models/{cv_model, idf_model, kmeans_k{K}}
         /stacksample/results/{cluster_assignments.parquet, metrics_summary.csv, cluster_top_terms.parquet}
"""

import argparse
from src.common.paths import (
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


def main() -> None:
    args = parse_args()
    # TODO (TV3):
    # 1. Đọc args.input
    # 2. Pipeline CountVectorizer -> IDF -> Normalizer(p=2.0), lưu cv_model, idf_model, tfidf_features.parquet
    # 3. Khảo sát K trong args.k_list bằng KMeans(initMode='k-means||', distanceMeasure='cosine', seed=args.seed)
    #    và tính Silhouette bằng ClusteringEvaluator(metricName='silhouette', distanceMeasure='cosine')
    # 4. Chạy thêm 1 thí nghiệm đối chiếu (BisectingKMeans với best_k) -> ghi metrics_summary.csv
    # 5. Với best_k: lưu model, cluster_assignments.parquet (gồm dist_to_centroid), cluster_top_terms.parquet
    _ = (
        HDFS_FEATURES_TFIDF_PARQUET,
        HDFS_CLUSTER_ASSIGNMENTS_PARQUET,
        HDFS_METRICS_SUMMARY_CSV,
        HDFS_CLUSTER_TOP_TERMS_PARQUET,
    )
    raise NotImplementedError(f"TV3 cần cài đặt Stage 3 (k_list={args.k_list}, best_k={args.best_k})")


if __name__ == "__main__":
    main()
