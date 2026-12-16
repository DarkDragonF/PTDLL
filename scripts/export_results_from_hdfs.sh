#!/usr/bin/env bash
set -euo pipefail

# Stage 5 (TV5): Kéo kết quả tổng hợp từ HDFS về thư mục cục bộ outputs/hdfs_exports/
# và trích xuất mẫu vector TF-IDF thưa phục vụ vẽ biểu đồ TruncatedSVD 2D.

OUT_DIR="${1:-/workspace/outputs/hdfs_exports}"
SVD_SAMPLE_SIZE="${2:-${SVD_SAMPLE_SIZE:-5000}}"
HDFS_DIR="/stacksample/results"
HDFS_FEATURES_PATH="/stacksample/features/tfidf_features.parquet"
HDFS_ASSIGNMENTS_PATH="$HDFS_DIR/cluster_assignments.parquet"

for cmd in hdfs spark-submit; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[ERROR] Không tìm thấy lệnh '$cmd'. Hãy chạy script này bên trong container spark-client." >&2
    exit 1
  fi
done

mkdir -p "$OUT_DIR"

FILES=(
  metrics_summary.csv
  cluster_top_terms.parquet
  cluster_top_tags.parquet
  cluster_sample_questions.parquet
  external_eval_metrics.json
)

echo "[Export] Kiểm tra các tệp kết quả trên HDFS..."

for name in "${FILES[@]}"; do
  if ! hdfs dfs -test -e "$HDFS_DIR/$name"; then
    echo "[ERROR] Thiếu tệp trên HDFS: $HDFS_DIR/$name" >&2
    exit 1
  fi
done

for req_path in "$HDFS_FEATURES_PATH" "$HDFS_ASSIGNMENTS_PATH"; do
  if ! hdfs dfs -test -e "$req_path"; then
    echo "[ERROR] Thiếu dữ liệu phục vụ SVD trên HDFS: $req_path" >&2
    exit 1
  fi
done

echo "[Export] Đang tải kết quả tổng hợp về $OUT_DIR ..."

for name in "${FILES[@]}"; do
  rm -rf "$OUT_DIR/$name"

  if [ "$name" = "metrics_summary.csv" ]; then
    if hdfs dfs -test -d "$HDFS_DIR/$name"; then
      hdfs dfs -getmerge "$HDFS_DIR/$name" "$OUT_DIR/$name"
    else
      hdfs dfs -get "$HDFS_DIR/$name" "$OUT_DIR/$name"
    fi
  else
    hdfs dfs -get "$HDFS_DIR/$name" "$OUT_DIR/$name"
  fi

  echo "[OK] $name"
done

echo "[Export] Đang trích mẫu $SVD_SAMPLE_SIZE vector TF-IDF cho SVD 2D..."

spark-submit \
  --master "local[2]" \
  --driver-memory 1g \
  --conf spark.ui.enabled=false \
  /workspace/src/viz/export_svd_sample.py \
  --features "$HDFS_FEATURES_PATH" \
  --assignments "$HDFS_ASSIGNMENTS_PATH" \
  --sample-size "$SVD_SAMPLE_SIZE" \
  --output "$OUT_DIR/svd_sample.jsonl"

echo "[Export] Hoàn tất xuất toàn bộ dữ liệu phục vụ Stage 5."
ls -lh "$OUT_DIR"
