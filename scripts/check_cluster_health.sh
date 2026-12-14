#!/usr/bin/env bash
set -euo pipefail

# Kiểm tra sức khỏe cụm Hadoop (HDFS + YARN) và đồng bộ phiên bản Java/Python/Spark.
# Hỗ trợ cờ --smoke-test để chạy 1 PySpark MLlib job mini trên YARN xác minh toàn bộ chuỗi.

RUN_SMOKE_TEST=0

usage() {
  cat <<'EOF'
Sử dụng: bash /workspace/scripts/check_cluster_health.sh [--smoke-test]

Tùy chọn:
  --smoke-test   Chạy thêm PySpark MLlib smoke test (Normalizer + KMeans cosine)
                 qua YARN client mode và kiểm tra khớp phiên bản Python Driver/Executor.
  -h, --help     Hiển thị hướng dẫn này
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --smoke-test)
      RUN_SMOKE_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Tham số không hợp lệ: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

for cmd in java python3 hadoop hdfs yarn spark-submit; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Không tìm thấy lệnh '$cmd'. Hãy chạy bên trong container spark-client." >&2
    exit 1
  fi
done

echo "=== [1/3] Phiên bản Runtime (Java / Python / Hadoop / Spark) ==="
echo "--- Java ---"
java -version 2>&1 | head -n 3
echo "--- Python ---"
python3 --version
echo "--- Hadoop ---"
hadoop version | head -n 2
echo "--- Spark ---"
spark-submit --version 2>&1 | grep -E "version|Scala|Using" | head -n 4

echo ""
echo "=== [2/3] Trạng thái HDFS (SafeMode & Live DataNodes) ==="
hdfs dfsadmin -safemode get
hdfs dfsadmin -report | grep -E "Live datanodes|Configured Capacity|DFS Remaining|DFS Used%" || true

echo ""
echo "=== [3/3] Trạng thái YARN NodeManagers ==="
yarn node -list

if [ "$RUN_SMOKE_TEST" -eq 1 ]; then
  echo ""
  echo "=== [Smoke Test] Chạy PySpark MLlib + Parquet + HDFS trên YARN ==="
  SMOKE_SCRIPT="$(mktemp /tmp/stacksample_smoke_XXXXXX.py)"
  SMOKE_HDFS_PATH="/tmp/stacksample_smoke_test_$$"

  cleanup() {
    rm -f "$SMOKE_SCRIPT"
    hdfs dfs -rm -r -f "$SMOKE_HDFS_PATH" >/dev/null 2>&1 || true
  }
  trap cleanup EXIT

  cat >"$SMOKE_SCRIPT" <<EOF
import sys
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import Normalizer
from pyspark.ml.linalg import Vectors
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("StackSample-Infra-SmokeTest").getOrCreate()
sc = spark.sparkContext

driver_py = sys.version_info[:2]
executor_pys = sc.parallelize(range(4), 2).map(lambda _: sys.version_info[:2]).distinct().collect()
assert executor_pys == [driver_py], f"Python mismatch: driver={driver_py}, executors={executor_pys}"
print(f"[SmokeTest] Python version matched across Driver and YARN Executors: {driver_py}")

rows = [
    (1, Vectors.dense([1.0, 0.1, 0.0])),
    (2, Vectors.dense([0.9, 0.2, 0.0])),
    (3, Vectors.dense([1.1, 0.0, 0.1])),
    (4, Vectors.dense([0.0, 0.1, 1.0])),
    (5, Vectors.dense([0.1, 0.0, 0.9])),
    (6, Vectors.dense([0.0, 0.2, 1.1])),
]
df = spark.createDataFrame(rows, ["id", "raw_features"])
hdfs_path = "${SMOKE_HDFS_PATH}"
df.write.mode("overwrite").parquet(hdfs_path)
df_read = spark.read.parquet(hdfs_path)

norm = Normalizer(inputCol="raw_features", outputCol="features", p=2.0)
norm_df = norm.transform(df_read)

kmeans = KMeans(featuresCol="features", predictionCol="cluster_id", k=2, seed=42, distanceMeasure="cosine")
model = kmeans.fit(norm_df)
preds = model.transform(norm_df)
count = preds.count()
assert count == 6, f"Expected 6 rows, got {count}"
print(f"[SmokeTest] Parquet I/O + Normalizer + KMeans(cosine) succeeded on YARN (rows={count}, cost={model.summary.trainingCost:.6f})")
spark.stop()
EOF

  spark-submit \
    --master yarn \
    --deploy-mode client \
    --driver-memory 512m \
    --executor-memory 512m \
    --num-executors 1 \
    --executor-cores 1 \
    --conf spark.executor.memoryOverhead=256m \
    --conf spark.sql.shuffle.partitions=4 \
    --conf spark.driver.host=spark-client \
    --conf spark.driver.bindAddress=0.0.0.0 \
    --conf spark.pyspark.python=/usr/bin/python3 \
    --conf spark.pyspark.driver.python=/usr/bin/python3 \
    "$SMOKE_SCRIPT"
fi

echo ""
echo "=== Kiểm tra cụm Hadoop/YARN/Spark hoàn tất ==="
