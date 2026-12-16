#!/usr/bin/env bash
set -euo pipefail

# Chạy pipeline phân tán Stage 2 -> Stage 3 -> Stage 4 trên Spark/YARN.
# Mặc định dùng Profile B (16 GB RAM). Hỗ trợ --profile 8gb|16gb hoặc biến môi trường.

PROFILE="${PROFILE:-16gb}"
FROM_STAGE="${FROM_STAGE:-2}"
TO_STAGE="${TO_STAGE:-4}"
K_LIST="${K_LIST:-8,10,12,15,20}"
BEST_K="${BEST_K:-12}"
VOCAB_SIZE="${VOCAB_SIZE:-}"
RUN_EXPORT=0

DRIVER_MEM_OVERRIDE="${DRIVER_MEM:-}"
EXEC_MEM_OVERRIDE="${EXEC_MEM:-}"
NUM_EXEC_OVERRIDE="${NUM_EXEC:-}"
EXEC_CORES_OVERRIDE="${EXEC_CORES:-}"
EXEC_OVERHEAD_OVERRIDE="${EXEC_OVERHEAD:-}"
SHUFFLE_PARTS_OVERRIDE="${SHUFFLE_PARTS:-}"

usage() {
  cat <<'EOF'
Sử dụng: bash /workspace/scripts/run_all_pipeline.sh [tùy chọn]

Tùy chọn:
  --profile 8gb|16gb   Chọn profile tài nguyên YARN/Spark (mặc định: 16gb)
  --from-stage N       Bắt đầu từ stage N (2, 3, hoặc 4; mặc định: 2)
  --to-stage N         Dừng ở stage N (2, 3, hoặc 4; mặc định: 4)
  --k-list LIST        Danh sách K khảo sát ở Stage 3 (mặc định: 8,10,12,15,20)
  --best-k K           Giá trị K tốt nhất dùng cho Stage 3 & Stage 4 (mặc định: 12)
  --vocab-size N       Kích thước từ điển CountVectorizer ở Stage 3
                       (mặc định theo profile: 10000 cho 8gb, 15000 cho 16gb)
  --export             Tự động chạy export_results_from_hdfs.sh sau khi xong
  -h, --help           Hiển thị hướng dẫn này

Có thể ghi đè qua biến môi trường:
  PROFILE, DRIVER_MEM, EXEC_MEM, NUM_EXEC, EXEC_CORES, EXEC_OVERHEAD, SHUFFLE_PARTS,
  K_LIST, BEST_K, VOCAB_SIZE
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)
      PROFILE="$2"
      shift 2
      ;;
    --from-stage)
      FROM_STAGE="$2"
      shift 2
      ;;
    --to-stage)
      TO_STAGE="$2"
      shift 2
      ;;
    --k-list)
      K_LIST="$2"
      shift 2
      ;;
    --best-k)
      BEST_K="$2"
      shift 2
      ;;
    --vocab-size)
      VOCAB_SIZE="$2"
      shift 2
      ;;
    --export)
      RUN_EXPORT=1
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

case "$PROFILE" in
  8gb)
    DEFAULT_DRIVER_MEM="1g"
    DEFAULT_EXEC_MEM="1g"
    DEFAULT_NUM_EXEC="1"
    DEFAULT_EXEC_CORES="2"
    DEFAULT_EXEC_OVERHEAD="384m"
    DEFAULT_SHUFFLE_PARTS="16"
    DEFAULT_VOCAB_SIZE="10000"
    ;;
  16gb)
    DEFAULT_DRIVER_MEM="2g"
    DEFAULT_EXEC_MEM="2g"
    DEFAULT_NUM_EXEC="2"
    DEFAULT_EXEC_CORES="2"
    DEFAULT_EXEC_OVERHEAD="512m"
    DEFAULT_SHUFFLE_PARTS="32"
    DEFAULT_VOCAB_SIZE="15000"
    ;;
  *)
    echo "ERROR: --profile phải là '8gb' hoặc '16gb' (nhận: '$PROFILE')." >&2
    exit 1
    ;;
esac

if ! [[ "$FROM_STAGE" =~ ^[234]$ ]] || ! [[ "$TO_STAGE" =~ ^[234]$ ]] || [ "$FROM_STAGE" -gt "$TO_STAGE" ]; then
  echo "ERROR: --from-stage ($FROM_STAGE) và --to-stage ($TO_STAGE) phải nằm trong {2, 3, 4} với from <= to." >&2
  exit 1
fi

DRIVER_MEM="${DRIVER_MEM_OVERRIDE:-$DEFAULT_DRIVER_MEM}"
EXEC_MEM="${EXEC_MEM_OVERRIDE:-$DEFAULT_EXEC_MEM}"
NUM_EXEC="${NUM_EXEC_OVERRIDE:-$DEFAULT_NUM_EXEC}"
EXEC_CORES="${EXEC_CORES_OVERRIDE:-$DEFAULT_EXEC_CORES}"
EXEC_OVERHEAD="${EXEC_OVERHEAD_OVERRIDE:-$DEFAULT_EXEC_OVERHEAD}"
SHUFFLE_PARTS="${SHUFFLE_PARTS_OVERRIDE:-$DEFAULT_SHUFFLE_PARTS}"
VOCAB_SIZE="${VOCAB_SIZE:-$DEFAULT_VOCAB_SIZE}"

for cmd in spark-submit hdfs yarn python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Không tìm thấy lệnh '$cmd'. Hãy chạy bên trong container spark-client." >&2
    exit 1
  fi
done

echo "=== [Pre-flight] Kiểm tra YARN NodeManager và dữ liệu HDFS đầu vào ==="
RUNNING_NMS="$(yarn node -list 2>/dev/null | grep -c "RUNNING" || true)"
if [ "$RUNNING_NMS" -lt 1 ]; then
  echo "ERROR: Không có YARN NodeManager ở trạng thái RUNNING. Hãy kiểm tra 'yarn node -list' và http://localhost:8088." >&2
  exit 1
fi
echo "  - YARN RUNNING NodeManagers: $RUNNING_NMS"

check_hdfs_exists() {
  local hdfs_path="$1"
  if ! hdfs dfs -test -e "$hdfs_path"; then
    echo "ERROR: Thiếu dữ liệu đầu vào trên HDFS: $hdfs_path" >&2
    exit 1
  fi
}

if [ "$FROM_STAGE" -eq 2 ]; then
  check_hdfs_exists /stacksample/raw/questions_sample.tsv
  check_hdfs_exists /stacksample/raw/Tags.csv
elif [ "$FROM_STAGE" -eq 3 ]; then
  check_hdfs_exists /stacksample/processed/questions_clean.parquet
elif [ "$FROM_STAGE" -eq 4 ]; then
  check_hdfs_exists /stacksample/results/cluster_assignments.parquet
  check_hdfs_exists /stacksample/raw/Tags.csv
fi

SRC_ZIP="$(mktemp /tmp/stacksample_src_XXXXXX.zip)"
cleanup() {
  rm -f "$SRC_ZIP"
}
trap cleanup EXIT

python3 - /workspace/src "$SRC_ZIP" <<'PY'
import sys
import zipfile
from pathlib import Path

src_dir = Path(sys.argv[1])
zip_path = Path(sys.argv[2])
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        if "__pycache__" in item.parts or item.suffix in {".pyc", ".pyo"}:
            continue
        zf.write(item, (Path("src") / item.relative_to(src_dir)).as_posix())
PY

COMMON_SUBMIT_OPTS=(
  --master yarn
  --deploy-mode client
  --driver-memory "$DRIVER_MEM"
  --executor-memory "$EXEC_MEM"
  --num-executors "$NUM_EXEC"
  --executor-cores "$EXEC_CORES"
  --conf "spark.executor.memoryOverhead=$EXEC_OVERHEAD"
  --conf "spark.sql.shuffle.partitions=$SHUFFLE_PARTS"
  --conf "spark.driver.host=spark-client"
  --conf "spark.driver.bindAddress=0.0.0.0"
  --conf "spark.pyspark.python=/usr/bin/python3"
  --conf "spark.pyspark.driver.python=/usr/bin/python3"
  --py-files "$SRC_ZIP"
)

echo "=== Cấu hình thực thi (Profile: $PROFILE) ==="
echo "  - Stage range     : $FROM_STAGE -> $TO_STAGE"
echo "  - Driver / Exec   : $DRIVER_MEM / ${NUM_EXEC}x${EXEC_MEM} (${EXEC_CORES} cores, overhead ${EXEC_OVERHEAD})"
echo "  - Shuffle parts   : $SHUFFLE_PARTS"
echo "  - K-Means params  : k_list=[$K_LIST], best_k=$BEST_K, vocab_size=$VOCAB_SIZE"

TOTAL_START="$(date +%s)"
STAGE2_SEC="skipped"
STAGE3_SEC="skipped"
STAGE4_SEC="skipped"

if [ "$FROM_STAGE" -le 2 ] && [ "$TO_STAGE" -ge 2 ]; then
  echo "=== [Stage 2] Tiền xử lý văn bản trên Spark/YARN ==="
  t0="$(date +%s)"
  spark-submit "${COMMON_SUBMIT_OPTS[@]}" /workspace/src/spark_jobs/02_spark_preprocess.py
  t1="$(date +%s)"
  STAGE2_SEC="$((t1 - t0))s"
fi

if [ "$FROM_STAGE" -le 3 ] && [ "$TO_STAGE" -ge 3 ]; then
  echo "=== [Stage 3] Trích xuất TF-IDF & Phân cụm K-Means trên Spark MLlib/YARN ==="
  t0="$(date +%s)"
  spark-submit "${COMMON_SUBMIT_OPTS[@]}" /workspace/src/spark_jobs/03_spark_tfidf_kmeans.py \
    --k-list "$K_LIST" \
    --best-k "$BEST_K" \
    --vocab-size "$VOCAB_SIZE"
  t1="$(date +%s)"
  STAGE3_SEC="$((t1 - t0))s"
fi

if [ "$FROM_STAGE" -le 4 ] && [ "$TO_STAGE" -ge 4 ]; then
  echo "=== [Stage 4] Hậu kiểm với Tags.csv & Đánh giá kết quả trên Spark/YARN ==="
  t0="$(date +%s)"
  spark-submit "${COMMON_SUBMIT_OPTS[@]}" /workspace/src/spark_jobs/04_spark_eval_tags.py \
    --best-k "$BEST_K"
  t1="$(date +%s)"
  STAGE4_SEC="$((t1 - t0))s"
fi

if [ "$RUN_EXPORT" -eq 1 ]; then
  echo "=== [Export] Kéo kết quả tổng hợp từ HDFS về outputs/hdfs_exports/ ==="
  bash /workspace/scripts/export_results_from_hdfs.sh
fi

TOTAL_END="$(date +%s)"
TOTAL_SEC="$((TOTAL_END - TOTAL_START))s"

echo ""
echo "=== TỔNG KẾT THỜI GIAN CHẠY PIPELINE ==="
echo "  - Stage 2 (Preprocess) : $STAGE2_SEC"
echo "  - Stage 3 (TF-IDF+KM)  : $STAGE3_SEC"
echo "  - Stage 4 (Tags Eval)  : $STAGE4_SEC"
echo "  - Tổng thời gian       : $TOTAL_SEC"

echo ""
echo "=== Danh sách đầu ra trên HDFS ==="
hdfs dfs -ls -h /stacksample/processed /stacksample/features /stacksample/models /stacksample/results || true

echo ""
echo "=== Web UI theo dõi & chụp minh chứng ==="
echo "  - HDFS NameNode UI        : http://localhost:9870"
echo "  - YARN ResourceManager UI : http://localhost:8088"
echo "  - Spark Application UI    : http://localhost:4040 (khi job đang chạy)"
