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
        rows = list(job.top_terms([[0, 2, 3], [1, 0, 0]], ["a", "b", "c"], [4, 2]))
        self.assertEqual(rows, [(0, 4, ["c", "b"], [3., 2.]), (1, 2, ["a"], [1.])])

    def test_max_iter(self):
        with patch("sys.argv", ["stage3"]):
            self.assertEqual(job.parse_args().max_iter, 30)
        with patch("sys.argv", ["stage3", "--max-iter", "7"]):
            self.assertEqual(job.parse_args().max_iter, 7)

    def test_cosine_zero(self):
        from pyspark.ml.linalg import Vectors

        zero = Vectors.sparse(2, {})
        unit = Vectors.dense([1., 0.])
        self.assertEqual(job.cosine_distance(zero, unit), 1.0)
        self.assertEqual(job.cosine_distance(unit, zero), 1.0)
        self.assertEqual(job.cosine_distance(zero, zero), 1.0)
        self.assertEqual(job.cosine_distance(unit, unit), 0.0)


def test_local_spark(tmp_path):
    from pyspark.ml.feature import IDFModel
    from pyspark.sql import SparkSession
    from pyspark.ml.clustering import KMeansModel

    spark = (SparkSession.builder.master("local[2]").appName("Stage3Test")
             .config("spark.sql.shuffle.partitions", "2")
             .config("spark.hadoop.fs.defaultFS", "file:///")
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
                               vocab_size=50, min_df=1., max_df=0.9, seed=42, max_iter=7)
        with patch.multiple(job, **paths), patch.object(job, "hdfs_kmeans_model_path",
                                                        return_value=root + "/model"):
            job.run(spark, args)
        model = KMeansModel.load(root + "/model")
        assert len(model.clusterCenters()) == 3
        assert model.getMaxIter() == 7
        assert IDFModel.load(paths["HDFS_IDF_MODEL"]).getMinDocFreq() == 1

        features = spark.read.parquet(paths["HDFS_FEATURES_TFIDF_PARQUET"])
        assert features.dtypes == [
            ("id", "bigint"), ("title", "string"), ("tokens", "array<string>"),
            ("raw_features", "vector"), ("tfidf_raw", "vector"), ("features", "vector"),
        ]
        assert features.count() == 6
        assignments = spark.read.parquet(paths["HDFS_CLUSTER_ASSIGNMENTS_PARQUET"])
        assert assignments.dtypes == [
            ("id", "bigint"), ("title", "string"), ("cluster_id", "int"),
            ("dist_to_centroid", "double"),
        ]
        labels = assignments.collect()
        assert sorted(r.id for r in labels) == list(range(6))
        assert all(abs(r.dist_to_centroid) < 1e-6 for r in labels)

        terms = spark.read.parquet(paths["HDFS_CLUSTER_TOP_TERMS_PARQUET"])
        assert terms.dtypes == [
            ("cluster_id", "int"), ("cluster_size", "bigint"),
            ("top_terms", "array<string>"), ("top_weights", "array<double>"),
        ]
        clusters = terms.collect()
        assert sorted(r.cluster_id for r in clusters) == [0, 1, 2]
        assert {word for r in clusters for word in r.top_terms} == {"python", "java", "sql"}
        for row in clusters:
            assert row.cluster_size == sum(r.cluster_id == row.cluster_id for r in labels)
            assert 0 < len(row.top_terms) == len(row.top_weights) <= 10
            assert row.top_weights == sorted(row.top_weights, reverse=True)
            assert min(row.top_weights) > 0

        metrics = spark.read.csv(paths["HDFS_METRICS_SUMMARY_CSV"], header=True, inferSchema=True)
        assert len(metrics.inputFiles()) == 1
        assert metrics.dtypes == [
            ("experiment", "string"), ("k", "int"), ("training_cost", "double"),
            ("silhouette_cosine", "double"), ("runtime_sec", "double"),
        ]
        runs = metrics.collect()
        assert sorted((r.experiment, r.k) for r in runs) == [
            ("BisectingKMeans", 3), ("KMeans", 2), ("KMeans", 3),
        ]
        assert all(r.runtime_sec >= 0 and r.runtime_sec == round(r.runtime_sec, 3) for r in runs)
    finally:
        spark.stop()
