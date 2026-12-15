import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

job = importlib.import_module("src.spark_jobs.03_spark_tfidf_kmeans")


class Stage3Tests(unittest.TestCase):
    def test_best_k_runs_once(self):
        self.assertEqual(job.candidate_ks("2,3,2", 4), [2, 3, 4])
        self.assertEqual(job.candidate_ks("3,2", 2), [3, 2])
        for invalid in ("1,3", "3,", "", "abc"):
            with self.assertRaises(ValueError):
                job.candidate_ks(invalid, 3)

    def test_terms_are_ranked_without_zero_weights(self):
        rows = list(job.top_terms([[0, 2, 3], [1, 0, 0]], ["a", "b", "c"], 2))
        self.assertEqual(rows, [(0, 1, "c", 3.), (0, 2, "b", 2.), (1, 1, "a", 1.)])


def test_local_spark(tmp_path):
    import pytest
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    from pyspark.ml.clustering import KMeansModel

    spark = (SparkSession.builder.master("local[2]").appName("Stage3Test")
             .config("spark.sql.shuffle.partitions", "2")
             .config("spark.ui.enabled", "false").getOrCreate())
    root = tmp_path.as_uri()
    paths = {key: root + "/" + key for key in (
        "HDFS_CV_MODEL", "HDFS_IDF_MODEL", "HDFS_CLUSTER_ASSIGNMENTS_PARQUET",
        "HDFS_CLUSTER_TOP_TERMS_PARQUET", "HDFS_FEATURES_TFIDF_PARQUET",
        "HDFS_METRICS_SUMMARY_CSV",
    )}
    try:
        rows = [(i, str(i), [word, word, "common"]) for i, word in
                enumerate(["python", "python", "java", "java", "sql", "sql"])]
        rows.append((6, "zero", ["common"] * 3))
        spark.createDataFrame(rows, ["id", "title", "tokens"]).write.parquet(root + "/input")
        args = SimpleNamespace(input=root + "/input", k_list="2,3", best_k=3,
                               vocab_size=50, min_df=1., max_df=0.9, seed=42)
        with patch.multiple(job, **paths), patch.object(job, "hdfs_kmeans_model_path",
                                                        return_value=root + "/model"):
            job.run(spark, args)
        assert len(KMeansModel.load(root + "/model").clusterCenters()) == 3
        assignments = spark.read.parquet(paths["HDFS_CLUSTER_ASSIGNMENTS_PARQUET"]).collect()
        assert {r.id for r in assignments} == set(range(6))
        assert all(abs(r.dist_to_centroid) < 1e-6 for r in assignments)
        terms = spark.read.parquet(paths["HDFS_CLUSTER_TOP_TERMS_PARQUET"]).collect()
        assert {r.term for r in terms} == {"python", "java", "sql"}
        metrics = spark.read.csv(paths["HDFS_METRICS_SUMMARY_CSV"], header=True).collect()
        assert {(r.algorithm, r.k) for r in metrics} == {
            ("KMeans", "2"), ("KMeans", "3"), ("BisectingKMeans", "3")
        }
    finally:
        spark.stop()
