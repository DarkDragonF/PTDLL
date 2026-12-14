#!/usr/bin/env bash
set -euo pipefail

# Chạy toàn bộ pipeline phân tán Stage 2 -> Stage 3 -> Stage 4 trên YARN
# Mặc định dùng Profile B (16 GB RAM). Có thể ghi đè qua biến môi trường khi chạy máy 8 GB RAM.

DRIVER_MEM="${DRIVER_MEM:-2g}"
EXEC_MEM="${EXEC_MEM:-2g}"
NUM_EXEC="${NUM_EXEC:-2}"
EXEC_CORES="${EXEC_CORES:-2}"
EXEC_OVERHEAD="${EXEC_OVERHEAD:-512m}"
SHUFFLE_PARTS="${SHUFFLE_PARTS:-32}"
K_LIST="${K_LIST:-8,10,12,15,20}"
BEST_K="${BEST_K:-12}"

COMMON_SUBMIT_OPTS=(
  --master yarn
  --deploy-mode client
  --driver-memory "$DRIVER_MEM"
  --executor-memory "$EXEC_MEM"
  --num-executors "$NUM_EXEC"
  --executor-cores "$EXEC_CORES"
  --conf "spark.executor.memoryOverhead=$EXEC_OVERHEAD"
  --conf "spark.sql.shuffle.partitions=$SHUFFLE_PARTS"
)

echo "=== [Stage 2] Tiền xử lý văn bản trên Spark/YARN ==="
spark-submit "${COMMON_SUBMIT_OPTS[@]}" /workspace/src/spark_jobs/02_spark_preprocess.py

echo "=== [Stage 3] Trích xuất TF-IDF & Phân cụm K-Means trên Spark MLlib/YARN ==="
spark-submit "${COMMON_SUBMIT_OPTS[@]}" /workspace/src/spark_jobs/03_spark_tfidf_kmeans.py   --k-list "$K_LIST"   --best-k "$BEST_K"

echo "=== [Stage 4] Hậu kiểm với Tags.csv & Đánh giá kết quả trên Spark/YARN ==="
spark-submit "${COMMON_SUBMIT_OPTS[@]}" /workspace/src/spark_jobs/04_spark_eval_tags.py   --best-k "$BEST_K"

echo "=== Hoàn tất pipeline trên YARN ==="
