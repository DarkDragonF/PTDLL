"""Kiểm thử cấu hình hạ tầng Hadoop (HDFS + YARN), Spark, Docker Compose và scripts (TV1)."""

import math
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from src.common import paths

ROOT_DIR = Path(__file__).resolve().parent.parent


def _parse_xml_properties(xml_path: Path) -> dict[str, str]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    self_check = root.tag == "configuration"
    if not self_check:
        raise AssertionError(f"Root tag of {xml_path} must be <configuration>, got <{root.tag}>")
    props: dict[str, str] = {}
    for prop in root.findall("property"):
        name_el = prop.find("name")
        val_el = prop.find("value")
        if name_el is not None and name_el.text is not None:
            props[name_el.text.strip()] = (val_el.text or "").strip() if val_el is not None else ""
    return props


def _parse_spark_conf(conf_path: Path) -> dict[str, str]:
    conf: dict[str, str] = {}
    for raw_line in conf_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            conf[parts[0]] = parts[1].strip()
    return conf


def _mem_to_mb(val: str) -> int:
    match = re.fullmatch(r"(\d+)\s*([mgMG]?)", val.strip())
    if not match:
        raise ValueError(f"Unsupported memory spec: {val}")
    num = int(match.group(1))
    unit = match.group(2).lower()
    if unit == "g":
        return num * 1024
    return num


def _round_up_alloc(mb: int, min_alloc: int) -> int:
    return int(math.ceil(mb / min_alloc) * min_alloc)


class TestInfraConfig(unittest.TestCase):
    def test_paths_constants_and_helpers(self) -> None:
        self.assertEqual(paths.HDFS_NAMENODE_URI, "hdfs://namenode:9000")
        self.assertEqual(paths.HDFS_RAW_DIR, "/stacksample/raw")
        self.assertEqual(paths.HDFS_RAW_QUESTIONS_TSV, "/stacksample/raw/questions_sample.tsv")
        self.assertEqual(paths.HDFS_RAW_TAGS_CSV, "/stacksample/raw/Tags.csv")
        self.assertEqual(paths.HDFS_PROCESSED_CLEAN_PARQUET, "/stacksample/processed/questions_clean.parquet")
        self.assertEqual(paths.HDFS_FEATURES_TFIDF_PARQUET, "/stacksample/features/tfidf_features.parquet")
        self.assertEqual(paths.HDFS_CV_MODEL, "/stacksample/models/cv_model")
        self.assertEqual(paths.HDFS_IDF_MODEL, "/stacksample/models/idf_model")
        self.assertEqual(paths.hdfs_kmeans_model_path(12), "/stacksample/models/kmeans_k12")
        self.assertEqual(paths.HDFS_CLUSTER_ASSIGNMENTS_PARQUET, "/stacksample/results/cluster_assignments.parquet")
        self.assertEqual(paths.HDFS_METRICS_SUMMARY_CSV, "/stacksample/results/metrics_summary.csv")
        self.assertEqual(paths.HDFS_CLUSTER_TOP_TERMS_PARQUET, "/stacksample/results/cluster_top_terms.parquet")
        self.assertEqual(paths.HDFS_CLUSTER_TOP_TAGS_PARQUET, "/stacksample/results/cluster_top_tags.parquet")
        self.assertEqual(
            paths.HDFS_CLUSTER_SAMPLE_QUESTIONS_PARQUET,
            "/stacksample/results/cluster_sample_questions.parquet",
        )
        self.assertEqual(paths.HDFS_EXTERNAL_EVAL_JSON, "/stacksample/results/external_eval_metrics.json")

        self.assertEqual(
            paths.HDFS_REQUIRED_DIRS,
            (
                "/stacksample/raw",
                "/stacksample/processed",
                "/stacksample/features",
                "/stacksample/models",
                "/stacksample/results",
            ),
        )
        self.assertEqual(
            paths.with_hdfs_uri("/stacksample/raw/Tags.csv"),
            "hdfs://namenode:9000/stacksample/raw/Tags.csv",
        )
        self.assertEqual(
            paths.with_hdfs_uri("stacksample/raw/Tags.csv"),
            "hdfs://namenode:9000/stacksample/raw/Tags.csv",
        )
        self.assertEqual(
            paths.with_hdfs_uri("hdfs://namenode:9000/stacksample/raw/Tags.csv"),
            "hdfs://namenode:9000/stacksample/raw/Tags.csv",
        )
        self.assertIn("8gb", paths.RESOURCE_PROFILES)
        self.assertIn("16gb", paths.RESOURCE_PROFILES)
        self.assertEqual(paths.RESOURCE_PROFILES["8gb"]["yarn_vcores"], 4)
        self.assertEqual(paths.RESOURCE_PROFILES["16gb"]["yarn_vcores"], 6)
        self.assertEqual(paths.DEFAULT_BEST_K, 12)
        self.assertEqual(paths.MIN_TOKEN_COUNT, 3)

    def test_hadoop_xml_configs(self) -> None:
        core = _parse_xml_properties(ROOT_DIR / "configs" / "core-site.xml")
        self.assertEqual(core["fs.defaultFS"], "hdfs://namenode:9000")

        hdfs = _parse_xml_properties(ROOT_DIR / "configs" / "hdfs-site.xml")
        self.assertEqual(hdfs["dfs.replication"], "1")
        self.assertEqual(hdfs["dfs.blocksize"], "134217728")
        self.assertEqual(hdfs["dfs.namenode.name.dir"], "file:///hadoop/dfs/name")
        self.assertEqual(hdfs["dfs.datanode.data.dir"], "file:///hadoop/dfs/data")
        self.assertEqual(hdfs["dfs.permissions.enabled"], "false")

        mapred = _parse_xml_properties(ROOT_DIR / "configs" / "mapred-site.xml")
        self.assertEqual(mapred["mapreduce.framework.name"], "yarn")

        for yarn_rel in (
            "configs/yarn-site.xml",
            "configs/profiles/16gb/yarn-site.xml",
            "configs/profiles/8gb/yarn-site.xml",
        ):
            yarn = _parse_xml_properties(ROOT_DIR / yarn_rel)
            self.assertEqual(yarn["yarn.resourcemanager.hostname"], "resourcemanager")
            self.assertEqual(yarn["yarn.nodemanager.aux-services"], "mapreduce_shuffle")
            self.assertEqual(yarn["yarn.nodemanager.vmem-check-enabled"], "false")
            self.assertIn("PYSPARK_PYTHON", yarn["yarn.nodemanager.env-whitelist"])

    def test_spark_and_yarn_memory_math(self) -> None:
        profile_pairs = [
            ("configs/yarn-site.xml", "configs/spark-defaults.conf"),
            ("configs/profiles/16gb/yarn-site.xml", "configs/profiles/16gb/spark-defaults.conf"),
            ("configs/profiles/8gb/yarn-site.xml", "configs/profiles/8gb/spark-defaults.conf"),
        ]
        for yarn_rel, spark_rel in profile_pairs:
            with self.subTest(yarn=yarn_rel, spark=spark_rel):
                yarn = _parse_xml_properties(ROOT_DIR / yarn_rel)
                spark = _parse_spark_conf(ROOT_DIR / spark_rel)

                self.assertEqual(spark["spark.master"], "yarn")
                self.assertEqual(spark["spark.submit.deployMode"], "client")
                self.assertEqual(spark["spark.driver.host"], "spark-client")

                nm_mem = int(yarn["yarn.nodemanager.resource.memory-mb"])
                min_alloc = int(yarn["yarn.scheduler.minimum-allocation-mb"])
                max_alloc = int(yarn["yarn.scheduler.maximum-allocation-mb"])

                exec_mem = _mem_to_mb(spark["spark.executor.memory"])
                exec_over = _mem_to_mb(spark["spark.executor.memoryOverhead"])
                num_exec = int(spark["spark.executor.instances"])
                am_mem = _mem_to_mb(spark["spark.yarn.am.memory"])
                am_over = _mem_to_mb(spark["spark.yarn.am.memoryOverhead"])

                exec_total = exec_mem + exec_over
                am_total = am_mem + am_over

                self.assertLessEqual(exec_total, max_alloc)
                self.assertLessEqual(am_total, max_alloc)

                total_yarn_alloc = _round_up_alloc(am_total, min_alloc) + num_exec * _round_up_alloc(
                    exec_total, min_alloc
                )
                self.assertLessEqual(total_yarn_alloc, nm_mem)

                nm_vcores = int(yarn["yarn.nodemanager.resource.cpu-vcores"])
                exec_cores = int(spark["spark.executor.cores"])
                self.assertLessEqual(1 + num_exec * exec_cores, nm_vcores)

    def test_docker_compose_structure(self) -> None:
        compose = yaml.safe_load((ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8"))
        services = compose["services"]
        expected_services = {"namenode", "datanode", "resourcemanager", "nodemanager", "spark-client"}
        self.assertEqual(set(services.keys()), expected_services)

        all_ports: set[str] = set()
        for name, svc in services.items():
            self.assertEqual(svc["image"], "stacksample-hadoop-spark:3.5.3")
            for p in svc.get("ports", []):
                all_ports.add(str(p).split(":")[0])
            if name != "spark-client":
                self.assertIn("healthcheck", svc, f"{name} must define a healthcheck")

        for port in ("9870", "9000", "9864", "8088", "8042", "4040"):
            self.assertIn(port, all_ports)

        self.assertIn("hadoop-net", compose["networks"])
        self.assertIn("hadoop_namenode", compose["volumes"])
        self.assertIn("hadoop_datanode", compose["volumes"])

    def test_dockerfile_and_requirements(self) -> None:
        dockerfile_text = (ROOT_DIR / "docker" / "spark-client" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("ubuntu:22.04", dockerfile_text)
        self.assertIn("openjdk-11", dockerfile_text)
        self.assertIn("apache/hadoop:3.3.6", dockerfile_text)
        self.assertIn("apache/spark:3.5.3-scala2.12-java11-python3-ubuntu", dockerfile_text)
        self.assertIn("COPY --from=hadoop-dist /opt/hadoop /opt/hadoop", dockerfile_text)
        self.assertIn("COPY --from=spark-dist /opt/spark /opt/spark", dockerfile_text)
        self.assertIn("docker/entrypoint.sh", dockerfile_text)
        self.assertIn("HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop", dockerfile_text)
        self.assertIn("YARN_CONF_DIR=/opt/hadoop/etc/hadoop", dockerfile_text)
        self.assertNotIn("SPARK_DIST_CLASSPATH", dockerfile_text)

        req_text = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("pyspark==3.5.3", req_text)
        self.assertIn("pyyaml", req_text.lower())
        self.assertRegex(req_text, r"numpy>=1\.26\.0,<2\.0\.0")

    def test_gitignore_rules(self) -> None:
        gi_lines = [line.strip() for line in (ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()]
        for rule in (
            "data/raw/*",
            "!data/raw/.gitkeep",
            "data/staged/*",
            "!data/staged/.gitkeep",
            "*.parquet",
            ".venv/",
            "!outputs/tables/*.csv",
        ):
            self.assertIn(rule, gi_lines)

    def test_lf_line_endings_and_shell_safety(self) -> None:
        lf_paths: list[Path] = [
            ROOT_DIR / "docker" / "entrypoint.sh",
            ROOT_DIR / "docker" / "hadoop-base.env",
            ROOT_DIR / "docker" / "spark-client" / "Dockerfile",
            ROOT_DIR / "docker-compose.yml",
            ROOT_DIR / "scripts" / "01_hdfs_ingest.sh",
            ROOT_DIR / "scripts" / "run_all_pipeline.sh",
            ROOT_DIR / "scripts" / "check_cluster_health.sh",
            ROOT_DIR / "scripts" / "export_results_from_hdfs.sh",
        ]
        lf_paths.extend(sorted((ROOT_DIR / "configs").rglob("*.xml")))
        lf_paths.extend(sorted((ROOT_DIR / "configs").rglob("*.conf")))

        for path in lf_paths:
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {path.relative_to(ROOT_DIR)}")

        for sh_rel in (
            "docker/entrypoint.sh",
            "scripts/01_hdfs_ingest.sh",
            "scripts/run_all_pipeline.sh",
            "scripts/check_cluster_health.sh",
            "scripts/export_results_from_hdfs.sh",
        ):
            text = (ROOT_DIR / sh_rel).read_text(encoding="utf-8")
            self.assertTrue(text.startswith("#!/usr/bin/env bash\n"), f"{sh_rel} missing bash shebang")
            self.assertIn("set -euo pipefail", text, f"{sh_rel} missing strict mode")

        run_all_text = (ROOT_DIR / "scripts" / "run_all_pipeline.sh").read_text(encoding="utf-8")
        self.assertIn("--py-files", run_all_text)


if __name__ == "__main__":
    unittest.main()
