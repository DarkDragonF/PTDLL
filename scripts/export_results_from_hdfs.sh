
#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/workspace/outputs/hdfs_exports}"
HDFS_DIR="/stacksample/results"

mkdir -p "$OUT_DIR"

FILES=(
    metrics_summary.csv
    cluster_top_terms.parquet
    cluster_top_tags.parquet
    cluster_sample_questions.parquet
    external_eval_metrics.json
)

echo "[Export] Checking HDFS results..."

for name in "${FILES[@]}"; do
    if ! hdfs dfs -test -e "$HDFS_DIR/$name"; then
        echo "[ERROR] Missing: $HDFS_DIR/$name" >&2
        exit 1
    fi
done

echo "[Export] Exporting results..."

for name in "${FILES[@]}"; do
    rm -rf "$OUT_DIR/$name"

    if [ "$name" = "metrics_summary.csv" ]; then
        hdfs dfs -getmerge \
            "$HDFS_DIR/$name" \
            "$OUT_DIR/$name"
    else
        hdfs dfs -get \
            "$HDFS_DIR/$name" \
            "$OUT_DIR/$name"
    fi

    echo "[OK] $name"
done

echo "[Export] Exporting TF-IDF sample..."

spark-submit \
    --master "local[2]" \
    --driver-memory 1g \
    /workspace/src/viz/export_svd_sample.py \
    --sample-size 3000 \
    --output "$OUT_DIR/svd_sample.jsonl"
    
echo "[Export] All results exported successfully."
ls -lh "$OUT_DIR"
