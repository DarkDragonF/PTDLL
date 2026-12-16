"""Kiểm thử đơn vị và tích hợp cục bộ cho Stage 5 (TV5)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import paths

HAS_VIZ_DEPS = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("pandas", "numpy", "pyarrow", "matplotlib", "seaborn", "scipy", "sklearn", "PIL")
)
HAS_PYSPARK = importlib.util.find_spec("pyspark") is not None

export_svd = importlib.import_module("src.viz.export_svd_sample")
viz = importlib.import_module("src.viz.05_visualize_report") if HAS_VIZ_DEPS else None


class TestStage5PureAndCli(unittest.TestCase):
    def test_export_svd_parse_args_defaults(self) -> None:
        args = export_svd.parse_args([])
        self.assertEqual(args.features, paths.HDFS_FEATURES_TFIDF_PARQUET)
        self.assertEqual(args.assignments, paths.HDFS_CLUSTER_ASSIGNMENTS_PARQUET)
        self.assertEqual(args.sample_size, 5000)
        self.assertEqual(args.seed, paths.DEFAULT_SEED)
        self.assertEqual(args.output, f"{paths.LOCAL_OUTPUTS_EXPORTS_DIR}/svd_sample.jsonl")

    @unittest.skipUnless(HAS_VIZ_DEPS, "Requires pandas/matplotlib/seaborn/sklearn/PIL")
    def test_viz_parse_args_defaults(self) -> None:
        args = viz.parse_args([])
        self.assertEqual(args.exports_dir, paths.LOCAL_OUTPUTS_EXPORTS_DIR)
        self.assertEqual(args.figures_dir, paths.LOCAL_OUTPUTS_FIGURES_DIR)
        self.assertEqual(args.tables_dir, paths.LOCAL_OUTPUTS_TABLES_DIR)
        self.assertEqual(args.top_tags_heatmap, 10)

    @unittest.skipUnless(HAS_VIZ_DEPS, "Requires pandas/matplotlib/seaborn/sklearn/PIL")
    def test_escape_markdown_and_null_terms(self) -> None:
        import pandas as pd

        self.assertEqual(viz.escape_markdown("a|b\n<tag>"), r"a\|b &lt;tag&gt;")
        with tempfile.TemporaryDirectory() as tmpdir:
            terms_df = pd.DataFrame(
                [{"cluster_id": 0, "cluster_size": 5, "top_terms": None, "top_weights": None}]
            )
            tags_df = pd.DataFrame(
                columns=["cluster_id", "tag", "tag_count", "tag_ratio_in_cluster", "rank"]
            )
            questions_df = pd.DataFrame(
                columns=["cluster_id", "id", "title", "dist_to_centroid", "tags", "rank"]
            )
            profiles = viz.build_cluster_profiles(terms_df, tags_df, questions_df, tmpdir)
            self.assertEqual(profiles.loc[0, "top_10_terms"], "")
            self.assertEqual(profiles.loc[0, "pct"], 100.0)


@unittest.skipUnless(HAS_VIZ_DEPS, "Requires pandas/matplotlib/seaborn/sklearn/PIL")
class TestStage5Pipeline(unittest.TestCase):
    def _create_mock_exports(self, exports_dir: Path) -> None:
        import pandas as pd

        pd.DataFrame(
            [
                {
                    "experiment": "KMeans",
                    "k": 2,
                    "training_cost": 120.5,
                    "silhouette_cosine": 0.21,
                    "runtime_sec": 4.2,
                },
                {
                    "experiment": "KMeans",
                    "k": 3,
                    "training_cost": 95.0,
                    "silhouette_cosine": 0.34,
                    "runtime_sec": 5.1,
                },
                {
                    "experiment": "BisectingKMeans",
                    "k": 3,
                    "training_cost": 99.4,
                    "silhouette_cosine": 0.29,
                    "runtime_sec": 6.0,
                },
            ]
        ).to_csv(exports_dir / "metrics_summary.csv", index=False)

        pd.DataFrame(
            [
                {
                    "cluster_id": 0,
                    "cluster_size": 50,
                    "top_terms": ["python", "pandas", "dataframe"],
                    "top_weights": [0.5, 0.3, 0.2],
                },
                {
                    "cluster_id": 1,
                    "cluster_size": 30,
                    "top_terms": ["java", "spring", "maven"],
                    "top_weights": [0.6, 0.25, 0.15],
                },
                {
                    "cluster_id": 2,
                    "cluster_size": 20,
                    "top_terms": ["sql", "join", "postgres"],
                    "top_weights": [0.55, 0.3, 0.15],
                },
            ]
        ).to_parquet(exports_dir / "cluster_top_terms.parquet", index=False)

        # Cụm 2 cố tình không có tag nào để kiểm tra reindex heatmap vẫn giữ đủ 3 cụm.
        pd.DataFrame(
            [
                {
                    "cluster_id": 0,
                    "tag": "python",
                    "tag_count": 40,
                    "tag_ratio_in_cluster": 0.80,
                    "rank": 1,
                },
                {
                    "cluster_id": 0,
                    "tag": "pandas",
                    "tag_count": 20,
                    "tag_ratio_in_cluster": 0.40,
                    "rank": 2,
                },
                {
                    "cluster_id": 1,
                    "tag": "java",
                    "tag_count": 24,
                    "tag_ratio_in_cluster": 0.80,
                    "rank": 1,
                },
            ]
        ).to_parquet(exports_dir / "cluster_top_tags.parquet", index=False)

        pd.DataFrame(
            [
                {
                    "cluster_id": 0,
                    "id": 101,
                    "title": "How to filter DataFrame | pandas <v2>",
                    "dist_to_centroid": 0.05,
                    "tags": ["python", "pandas"],
                    "rank": 1,
                },
                {
                    "cluster_id": 1,
                    "id": 202,
                    "title": "Spring Boot bean injection",
                    "dist_to_centroid": 0.08,
                    "tags": ["java", "spring"],
                    "rank": 1,
                },
                {
                    "cluster_id": 2,
                    "id": 303,
                    "title": "PostgreSQL left join performance",
                    "dist_to_centroid": 0.11,
                    "tags": ["sql"],
                    "rank": 1,
                },
            ]
        ).to_parquet(exports_dir / "cluster_sample_questions.parquet", index=False)

        (exports_dir / "external_eval_metrics.json").write_text(
            json.dumps(
                {
                    "n_single_label_eval": 80,
                    "top_tags_used": ["python", "java", "sql"],
                    "purity": 0.85,
                    "nmi": 0.72,
                    "ari": 0.68,
                    "v_measure": 0.72,
                }
            ),
            encoding="utf-8",
        )

        svd_rows = []
        for idx in range(12):
            cid = idx % 3
            svd_rows.append(
                json.dumps(
                    {
                        "id": 1000 + idx,
                        "cluster_id": cid,
                        "size": 6,
                        "indices": [cid * 2, cid * 2 + 1],
                        "values": [0.8, 0.6],
                    }
                )
            )
        (exports_dir / "svd_sample.jsonl").write_text("\n".join(svd_rows) + "\n", encoding="utf-8")

    def test_end_to_end_stage5_outputs_and_dpi(self) -> None:
        import pandas as pd
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            exports_dir = root / "exports"
            figures_dir = root / "figures"
            tables_dir = root / "tables"
            exports_dir.mkdir()
            self._create_mock_exports(exports_dir)

            viz.main(
                [
                    "--exports-dir",
                    str(exports_dir),
                    "--figures-dir",
                    str(figures_dir),
                    "--tables-dir",
                    str(tables_dir),
                ]
            )

            expected_figures = (
                "fig_elbow_silhouette.png",
                "fig_cluster_sizes.png",
                "fig_cluster_tag_heatmap.png",
                "fig_svd_2d.png",
            )
            for fig_name in expected_figures:
                fig_path = figures_dir / fig_name
                self.assertTrue(fig_path.is_file(), f"Missing {fig_name}")
                self.assertGreater(fig_path.stat().st_size, 0)
                with Image.open(fig_path) as img:
                    dpi_x, dpi_y = img.info.get("dpi", (0, 0))
                    self.assertAlmostEqual(dpi_x, 300, delta=1)
                    self.assertAlmostEqual(dpi_y, 300, delta=1)

            profiles_csv = pd.read_csv(tables_dir / "cluster_profiles.csv")
            self.assertEqual(
                list(profiles_csv.columns),
                ["cluster_id", "cluster_size", "pct", "top_10_terms", "top_5_tags", "sample_titles"],
            )
            self.assertEqual(len(profiles_csv), 3)
            self.assertEqual(profiles_csv.loc[0, "pct"], 50.0)

            profiles_md = (tables_dir / "cluster_profiles.md").read_text(encoding="utf-8")
            self.assertIn("# Hồ sơ chi tiết các cụm chủ đề", profiles_md)
            self.assertIn(r"\|", profiles_md)
            self.assertIn("&lt;v2&gt;", profiles_md)

            algo_csv = pd.read_csv(tables_dir / "algorithm_comparison.csv")
            self.assertEqual(len(algo_csv), 3)

            eval_csv = pd.read_csv(tables_dir / "evaluation_summary.csv")
            self.assertEqual(len(eval_csv), 6)
            self.assertIn("top_tags_used", set(eval_csv["metric"]))

    def test_load_data_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                viz.load_data(tmpdir)

    def test_load_data_missing_column_raises(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmpdir:
            exports_dir = Path(tmpdir)
            self._create_mock_exports(exports_dir)
            pd.DataFrame([{"experiment": "KMeans", "k": 2}]).to_csv(
                exports_dir / "metrics_summary.csv", index=False
            )
            with self.assertRaises(ValueError):
                viz.load_data(exports_dir)

    def test_plot_svd_invalid_vector_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            exports_dir = root / "exports"
            exports_dir.mkdir()
            bad_rows = [
                json.dumps({"id": 1, "cluster_id": 0, "size": 4, "indices": [0, 1], "values": [1.0]}),
                json.dumps({"id": 2, "cluster_id": 1, "size": 4, "indices": [2], "values": [1.0]}),
            ]
            (exports_dir / "svd_sample.jsonl").write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                viz.plot_svd_2d(exports_dir, root / "figures")


@unittest.skipUnless(HAS_PYSPARK, "Requires pyspark")
class TestExportSvdSpark(unittest.TestCase):
    def test_export_svd_sample_local_spark(self) -> None:
        from pyspark.ml.linalg import Vectors
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.master("local[2]")
            .appName("TestStage5ExportSVD")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.hadoop.fs.defaultFS", "file:///")
            .getOrCreate()
        )
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                feat_path = (root / "tfidf.parquet").as_uri()
                assign_path = (root / "assign.parquet").as_uri()
                out_jsonl = root / "svd_sample.jsonl"

                feat_rows = [
                    (1, Vectors.sparse(4, [0, 2], [0.8, 0.6])),
                    (2, Vectors.sparse(4, [1], [1.0])),
                    (3, Vectors.sparse(4, [3], [1.0])),
                ]
                assign_rows = [(1, 0), (2, 1), (3, 1)]
                spark.createDataFrame(feat_rows, ["id", "features"]).write.parquet(feat_path)
                spark.createDataFrame(assign_rows, ["id", "cluster_id"]).write.parquet(assign_path)

                count = export_svd.export_svd_sample(
                    spark=spark,
                    features_path=feat_path,
                    assignments_path=assign_path,
                    output_path=out_jsonl,
                    sample_size=2,
                    seed=42,
                )
                self.assertEqual(count, 2)
                lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(lines), 2)
                self.assertEqual(set(lines[0].keys()), {"id", "cluster_id", "size", "indices", "values"})
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main()
