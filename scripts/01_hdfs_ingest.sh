#!/usr/bin/env bash
set -euo pipefail

# Stage 1: Tạo thư mục HDFS và đẩy dữ liệu đầu vào lên HDFS
# Lưu ý: chạy bên trong container có cài hdfs client hoặc namenode/spark-client.

echo "[Stage 1] Tạo cây thư mục chuẩn trên HDFS..."
hdfs dfs -mkdir -p /stacksample/raw
hdfs dfs -mkdir -p /stacksample/processed
hdfs dfs -mkdir -p /stacksample/features
hdfs dfs -mkdir -p /stacksample/models
hdfs dfs -mkdir -p /stacksample/results

if [ ! -f /workspace/data/staged/questions_sample.tsv ]; then
  echo "ERROR: Không tìm thấy /workspace/data/staged/questions_sample.tsv. Hãy chạy Stage 0 trước."
  exit 1
fi

if [ ! -f /workspace/data/raw/Tags.csv ]; then
  echo "ERROR: Không tìm thấy /workspace/data/raw/Tags.csv."
  exit 1
fi

echo "[Stage 1] Đẩy questions_sample.tsv và Tags.csv lên HDFS..."
hdfs dfs -put -f /workspace/data/staged/questions_sample.tsv /stacksample/raw/questions_sample.tsv
hdfs dfs -put -f /workspace/data/raw/Tags.csv /stacksample/raw/Tags.csv

echo "[Stage 1] Kiểm tra dung lượng & block trên HDFS..."
hdfs dfs -ls -h /stacksample/raw
hdfs fsck /stacksample/raw/questions_sample.tsv -files -blocks
