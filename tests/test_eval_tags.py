"""Kiểm thử đơn vị & tích hợp cục bộ cho Stage 4 (TV4 - 04_spark_eval_tags.py)."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from src.common import paths

eval_tags = importlib.import_module("src.spark_jobs.04_spark_eval_tags")


class TestEvalTagsPureLogic(unittest.TestCase):
    def test_parse_proxy_tags_normalizes_and_deduplicates(self) -> None:
        parsed = eval_tags.parse_proxy_tags(" Python , java, c# , python, C++ , ")
        self.assertEqual(parsed, ["python", "java", "c#", "c++"])

    def test_parse_proxy_tags_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            eval_tags.parse_proxy_tags(" , , ")

    def test_parse_args_defaults_match_paths(self) -> None:
        args = eval_tags.parse_args([])
        self.assertEqual(args.assignments, paths.HDFS_CLUSTER_ASSIGNMENTS_PARQUET)
        self.assertEqual(args.tags, paths.HDFS_RAW_TAGS_CSV)
        self.assertEqual(args.best_k, paths.DEFAULT_BEST_K)
        self.assertEqual(args.top_tags_output, paths.HDFS_CLUSTER_TOP_TAGS_PARQUET)
        self.assertEqual(
            args.sample_questions_output, paths.HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET
        )
        self.assertEqual(args.metrics_output, paths.HDFS_EXTERNAL_EVAL_JSON)
        self.assertEqual(args.top_n_tags, 10)
        self.assertEqual(args.top_n_questions, 3)

    def test_calculate_external_metrics_perfect_clustering(self) -> None:
        true_labels = ["python", "python", "java", "java", "c#", "c#"]
        pred_clusters = [2, 2, 0, 0, 1, 1]
        metrics = eval_tags.calculate_external_metrics(
            true_labels=true_labels,
            pred_clusters=pred_clusters,
            proxy_tags=["python", "java", "c#"],
        )
        self.assertEqual(metrics["n_single_label_eval"], 6)
        self.assertEqual(metrics["top_tags_used"], ["python", "java", "c#"])
        self.assertEqual(metrics["purity"], 1.0)
        self.assertEqual(metrics["nmi"], 1.0)
        self.assertEqual(metrics["ari"], 1.0)
        self.assertEqual(metrics["v_measure"], 1.0)

    def test_calculate_external_metrics_mixed_clustering(self) -> None:
        # Cluster 0: 3 python + 1 java (dominant=3)
        # Cluster 1: 4 java (dominant=4) -> purity = 7 / 8 = 0.875
        true_labels = ["python", "python", "python", "java", "java", "java", "java", "java"]
        pred_clusters = [0, 0, 0, 0, 1, 1, 1, 1]
        metrics = eval_tags.calculate_external_metrics(
            true_labels=true_labels,
            pred_clusters=pred_clusters,
            proxy_tags=["python", "java"],
        )
        self.assertEqual(metrics["n_single_label_eval"], 8)
        self.assertAlmostEqual(metrics["purity"], 0.875, places=6)
        self.assertGreater(metrics["nmi"], 0.0)
        self.assertLess(metrics["nmi"], 1.0)
        self.assertGreater(metrics["ari"], 0.0)
        self.assertLess(metrics["ari"], 1.0)
        self.assertAlmostEqual(metrics["v_measure"], metrics["nmi"], places=4)

    def test_calculate_external_metrics_empty(self) -> None:
        metrics = eval_tags.calculate_external_metrics([], [], ["python", "java"])
        self.assertEqual(metrics["n_single_label_eval"], 0)
        self.assertIsNone(metrics["purity"])
        self.assertIsNone(metrics["nmi"])
        self.assertIsNone(metrics["ari"])
        self.assertIsNone(metrics["v_measure"])

    def test_calculate_external_metrics_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            eval_tags.calculate_external_metrics(["python"], [0, 1], ["python"])


class TestEvalTagsSparkPipeline(unittest.TestCase):
    spark: SparkSession

    @classmethod
    def setUpClass(cls) -> None:
        cls.spark = (
            SparkSession.builder.master("local[2]")
            .appName("TestStage4EvalTags")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.hadoop.fs.defaultFS", "file:///")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.spark.stop()

    def test_prepare_assignments_missing_columns_raises(self) -> None:
        bad_df = self.spark.createDataFrame([(1, "Only id and title")], ["id", "title"])
        with self.assertRaises(ValueError):
            eval_tags.prepare_assignments(bad_df)

    def test_prepare_tags_filters_uppercase_na_and_normalizes(self) -> None:
        schema = StructType(
            [
                StructField("Id", StringType(), True),
                StructField("Tag", StringType(), True),
            ]
        )
        rows = [
            ("1", "NA"),
            ("1", " NA "),
            ("1", None),
            ("1", "   "),
            ("1", "na"),
            ("2", " Python "),
            ("2", "python"),
            ("3", "C#"),
            (None, "java"),
        ]
        raw_df = self.spark.createDataFrame(rows, schema=schema)
        cleaned = (
            eval_tags.prepare_tags(raw_df)
            .orderBy("id", "tag")
            .collect()
        )
        self.assertEqual(
            [(r["id"], r["tag"]) for r in cleaned],
            [(1, "na"), (2, "python"), (3, "c#")],
        )

    def test_run_stage4_warns_when_cluster_count_differs_from_best_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            assignments_path = str(tmp / "cluster_assignments.parquet")
            tags_path = str(tmp / "Tags.csv")
            top_tags_out = str(tmp / "cluster_top_tags.parquet")
            sample_q_out = str(tmp / "cluster_sample_questions.parquet")
            metrics_out = str(tmp / "external_eval_metrics.json")

            schema = StructType(
                [
                    StructField("id", LongType(), False),
                    StructField("title", StringType(), False),
                    StructField("cluster_id", IntegerType(), False),
                    StructField("dist_to_centroid", DoubleType(), False),
                ]
            )
            assignment_rows = [
                (1, "Python list comprehension", 0, 0.05),
                (2, "Java streams example", 1, 0.08),
            ]
            self.spark.createDataFrame(assignment_rows, schema=schema).write.mode(
                "overwrite"
            ).parquet(assignments_path)

            Path(tags_path).write_text("Id,Tag\n1,python\n2,java\n", encoding="utf-8")

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                metrics = eval_tags.run_stage4(
                    spark=self.spark,
                    assignments_path=assignments_path,
                    tags_path=tags_path,
                    top_tags_output=top_tags_out,
                    sample_questions_output=sample_q_out,
                    metrics_output=metrics_out,
                    best_k=5,
                    proxy_tags=["python", "java"],
                )

            output = stdout_buf.getvalue()
            self.assertIn("[Stage 4][WARN]", output)
            self.assertIn("(2)", output)
            self.assertIn("(5)", output)
            self.assertEqual(metrics["n_single_label_eval"], 2)
            self.assertEqual(metrics["purity"], 1.0)

    def test_end_to_end_stage4_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            assignments_path = str(tmp / "cluster_assignments.parquet")
            tags_path = str(tmp / "Tags.csv")
            top_tags_out = str(tmp / "cluster_top_tags.parquet")
            sample_q_out = str(tmp / "cluster_sample_questions.parquet")
            metrics_out = str(tmp / "external_eval_metrics.json")

            # 2 clusters:
            # Cluster 0 (4 questions):
            #   id=1 (dist=0.05): python, django        -> single proxy: python
            #   id=2 (dist=0.10): Python, pandas, NA    -> single proxy: python (NA filtered)
            #   id=3 (dist=0.20): python, sql           -> multi proxy (excluded from eval!)
            #   id=4 (dist=0.30): (no valid tags)       -> still counts in cluster_size=4
            # Cluster 1 (4 questions):
            #   id=5 (dist=0.02): java, spring          -> single proxy: java
            #   id=6 (dist=0.08): java, maven           -> single proxy: java
            #   id=7 (dist=0.15): c#, .net              -> single proxy: c#
            #   id=8 (dist=0.40): docker                -> 0 proxy tags (excluded from eval)
            schema = StructType(
                [
                    StructField("id", LongType(), False),
                    StructField("title", StringType(), False),
                    StructField("cluster_id", IntegerType(), False),
                    StructField("dist_to_centroid", DoubleType(), False),
                ]
            )
            assignment_rows = [
                (1, "Python Django ORM query", 0, 0.05),
                (2, "Pandas dataframe merge", 0, 0.10),
                (3, "Python SQLite connection", 0, 0.30),
                (4, "Untagged pythonic question", 0, 0.12),
                (5, "Spring Boot REST controller", 1, 0.02),
                (6, "Maven dependency conflict", 1, 0.08),
                (7, "C# async await pattern", 1, 0.15),
                (8, "Docker compose networking", 1, 0.40),
            ]
            self.spark.createDataFrame(assignment_rows, schema=schema).write.mode(
                "overwrite"
            ).parquet(assignments_path)

            # Tags.csv includes uppercase, whitespace, NA, duplicate rows, and unmatched Id=999
            tags_csv_content = "\n".join(
                [
                    "Id,Tag",
                    "1,python",
                    "1,python",
                    "1,django",
                    "2, Python ",
                    "2,pandas",
                    "2,NA",
                    "3,python",
                    "3,sql",
                    "4,NA",
                    "4,",
                    "5,java",
                    "5,spring",
                    "6,java",
                    "6,maven",
                    "7,C#",
                    "7,.net",
                    "8,docker",
                    "999,ruby",
                ]
            )
            Path(tags_path).write_text(tags_csv_content, encoding="utf-8")

            metrics = eval_tags.run_stage4(
                spark=self.spark,
                assignments_path=assignments_path,
                tags_path=tags_path,
                top_tags_output=top_tags_out,
                sample_questions_output=sample_q_out,
                metrics_output=metrics_out,
                best_k=2,
                top_n_tags=3,
                top_n_questions=3,
                proxy_tags=["python", "java", "c#", "sql"],
            )

            # 1. Verify cluster_top_tags.parquet schema & values
            top_tags_df = self.spark.read.parquet(top_tags_out)
            self.assertEqual(
                [(f.name, f.dataType.simpleString()) for f in top_tags_df.schema.fields],
                [
                    ("cluster_id", "int"),
                    ("tag", "string"),
                    ("tag_count", "bigint"),
                    ("tag_ratio_in_cluster", "double"),
                    ("rank", "int"),
                ],
            )
            c0_top = (
                top_tags_df.filter("cluster_id = 0").orderBy("rank").collect()
            )
            self.assertEqual(len(c0_top), 3)
            self.assertEqual(c0_top[0]["tag"], "python")
            self.assertEqual(c0_top[0]["tag_count"], 3)
            # 3 out of 4 questions in cluster 0 (including untagged id=4)
            self.assertAlmostEqual(c0_top[0]["tag_ratio_in_cluster"], 0.75, places=6)
            self.assertEqual(c0_top[0]["rank"], 1)

            c1_top = (
                top_tags_df.filter("cluster_id = 1").orderBy("rank").collect()
            )
            self.assertEqual(c1_top[0]["tag"], "java")
            self.assertEqual(c1_top[0]["tag_count"], 2)
            self.assertAlmostEqual(c1_top[0]["tag_ratio_in_cluster"], 0.5, places=6)

            # 2. Verify cluster_sample_questions.parquet schema & ordering
            sample_q_df = self.spark.read.parquet(sample_q_out)
            self.assertEqual(
                [(f.name, f.dataType.simpleString()) for f in sample_q_df.schema.fields],
                [
                    ("cluster_id", "int"),
                    ("id", "bigint"),
                    ("title", "string"),
                    ("dist_to_centroid", "double"),
                    ("tags", "array<string>"),
                    ("rank", "int"),
                ],
            )
            c0_samples = (
                sample_q_df.filter("cluster_id = 0").orderBy("rank").collect()
            )
            self.assertEqual([r["id"] for r in c0_samples], [1, 2, 4])
            self.assertEqual(c0_samples[0]["tags"], ["django", "python"])
            self.assertEqual(c0_samples[1]["tags"], ["pandas", "python"])
            self.assertEqual(c0_samples[2]["tags"], [])

            c1_samples = (
                sample_q_df.filter("cluster_id = 1").orderBy("rank").collect()
            )
            self.assertEqual([r["id"] for r in c1_samples], [5, 6, 7])
            self.assertEqual(c1_samples[2]["tags"], [".net", "c#"])

            # 3. Verify external_eval_metrics.json is a single file with exact keys & math
            metrics_file = Path(metrics_out)
            self.assertTrue(metrics_file.is_file(), "external_eval_metrics.json phải là tệp đơn")
            loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
            self.assertEqual(
                set(loaded.keys()),
                {"n_single_label_eval", "top_tags_used", "purity", "nmi", "ari", "v_measure"},
            )
            # Single-label proxy subset: id=1(python,c0), id=2(python,c0), id=5(java,c1), id=6(java,c1), id=7(c#,c1)
            # Total = 5; cluster 0 has 2 python (max=2), cluster 1 has 2 java + 1 c# (max=2) -> purity = 4/5 = 0.8
            self.assertEqual(loaded["n_single_label_eval"], 5)
            self.assertAlmostEqual(loaded["purity"], 0.8, places=6)
            self.assertEqual(loaded, metrics)


if __name__ == "__main__":
    unittest.main()
