#!/usr/bin/env bash
set -euo pipefail

# Kéo các bảng kết quả tổng hợp từ HDFS về thư mục cục bộ outputs/hdfs_exports/
# để Stage 5 (05_visualize_report.py) vẽ biểu đồ.

OUT_DIR="${1:-/workspace/outputs/hdfs_exports}"
mkdir -p "$OUT_DIR"

echo "[Export] Kéo kết quả tổng hợp từ /stacksample/results/ về $OUT_DIR ..."
rm -rf "$OUT_DIR/metrics_summary.csv"        "$OUT_DIR/cluster_top_terms.parquet"        "$OUT_DIR/cluster_top_tags.parquet"        "$OUT_DIR/cluster_sample_questions.parquet"        "$OUT_DIR/external_eval_metrics.json"

hdfs dfs -getmerge /stacksample/results/metrics_summary.csv "$OUT_DIR/metrics_summary.csv" ||   hdfs dfs -get /stacksample/results/metrics_summary.csv "$OUT_DIR/metrics_summary.csv"
hdfs dfs -get /stacksample/results/cluster_top_terms.parquet "$OUT_DIR/cluster_top_terms.parquet"
hdfs dfs -get /stacksample/results/cluster_top_tags.parquet "$OUT_DIR/cluster_top_tags.parquet"
hdfs dfs -get /stacksample/results/cluster_sample_questions.parquet "$OUT_DIR/cluster_sample_questions.parquet"
hdfs dfs -get /stacksample/results/external_eval_metrics.json "$OUT_DIR/external_eval_metrics.json"

echo "[Export] Hoàn tất xuất dữ liệu phục vụ trực quan hóa."
