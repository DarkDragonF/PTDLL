#!/usr/bin/env bash
set -euo pipefail

# Stage 1 (TV1): Tạo cây thư mục chuẩn trên HDFS, kiểm tra an toàn cụm,
# đẩy dữ liệu đầu vào lên HDFS và kiểm chứng block bằng hdfs fsck.

QUESTIONS_TSV="${QUESTIONS_TSV:-/workspace/data/staged/questions_sample.tsv}"
TAGS_CSV="${TAGS_CSV:-/workspace/data/raw/Tags.csv}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-60}"

usage() {
  cat <<'EOF'
Sử dụng: bash /workspace/scripts/01_hdfs_ingest.sh [tùy chọn]

Tùy chọn:
  --questions-tsv PATH   Đường dẫn file questions_sample.tsv cục bộ
                         (mặc định: /workspace/data/staged/questions_sample.tsv)
  --tags-csv PATH        Đường dẫn file Tags.csv cục bộ
                         (mặc định: /workspace/data/raw/Tags.csv)
  --wait-timeout SEC     Thời gian tối đa chờ HDFS Live DataNode (mặc định: 60)
  -h, --help             Hiển thị hướng dẫn này
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --questions-tsv)
      QUESTIONS_TSV="$2"
      shift 2
      ;;
    --tags-csv)
      TAGS_CSV="$2"
      shift 2
      ;;
    --wait-timeout)
      WAIT_TIMEOUT="$2"
      shift 2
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

if ! command -v hdfs >/dev/null 2>&1; then
  echo "ERROR: Không tìm thấy lệnh 'hdfs'. Hãy chạy script này bên trong container spark-client." >&2
  exit 1
fi

if [ ! -s "$QUESTIONS_TSV" ]; then
  echo "ERROR: Không tìm thấy hoặc file rỗng: $QUESTIONS_TSV" >&2
  echo "Gợi ý: Hãy chạy Stage 0 (src/prep/00_prepare_sample.py) trước khi ingest lên HDFS." >&2
  exit 1
fi

if [ ! -s "$TAGS_CSV" ]; then
  echo "ERROR: Không tìm thấy hoặc file rỗng: $TAGS_CSV" >&2
  echo "Gợi ý: Hãy đặt tệp Tags.csv tải từ Kaggle vào data/raw/Tags.csv." >&2
  exit 1
fi

echo "=== [Stage 1] Kiểm tra tệp cục bộ trước khi đẩy lên HDFS ==="
TSV_HEADER="$(head -n 1 "$QUESTIONS_TSV")"
TSV_TOTAL_LINES="$(wc -l < "$QUESTIONS_TSV" | tr -d ' ')"
TSV_DATA_ROWS=$((TSV_TOTAL_LINES > 0 ? TSV_TOTAL_LINES - 1 : 0))
TSV_SIZE="$(du -h "$QUESTIONS_TSV" | awk '{print $1}')"
TAGS_SIZE="$(du -h "$TAGS_CSV" | awk '{print $1}')"

echo "  - questions_sample.tsv: $QUESTIONS_TSV ($TSV_SIZE, $TSV_DATA_ROWS dòng dữ liệu)"
echo "  - Header TSV          : $TSV_HEADER"
echo "  - Tags.csv            : $TAGS_CSV ($TAGS_SIZE)"

echo "=== [Stage 1] Chờ HDFS thoát SafeMode và có Live DataNode ==="
hdfs dfsadmin -safemode wait >/dev/null

elapsed=0
live_dn=0
while [ "$elapsed" -lt "$WAIT_TIMEOUT" ]; do
  live_dn="$(hdfs dfsadmin -report 2>/dev/null | sed -n 's/.*Live datanodes (\([0-9]*\)).*/\1/p' | head -n 1 || true)"
  live_dn="${live_dn:-0}"
  if [ "$live_dn" -ge 1 ]; then
    break
  fi
  sleep 2
  elapsed=$((elapsed + 2))
done

if [ "$live_dn" -lt 1 ]; then
  echo "ERROR: Quá thời gian chờ ${WAIT_TIMEOUT}s nhưng chưa có Live DataNode trên HDFS." >&2
  echo "Gợi ý: Kiểm tra 'docker compose ps' và log của service datanode." >&2
  exit 1
fi
echo "  - HDFS sẵn sàng: Live datanodes = $live_dn"

echo "=== [Stage 1] Tạo cây thư mục chuẩn trên HDFS ==="
hdfs dfs -mkdir -p \
  /stacksample/raw \
  /stacksample/processed \
  /stacksample/features \
  /stacksample/models \
  /stacksample/results

echo "=== [Stage 1] Đẩy questions_sample.tsv và Tags.csv lên /stacksample/raw/ ==="
hdfs dfs -put -f "$QUESTIONS_TSV" /stacksample/raw/questions_sample.tsv
hdfs dfs -put -f "$TAGS_CSV" /stacksample/raw/Tags.csv

echo "=== [Stage 1] Kiểm chứng cấu trúc thư mục, dung lượng và HDFS block ==="
hdfs dfs -ls -h /stacksample
hdfs dfs -ls -h /stacksample/raw
hdfs dfs -du -h /stacksample/raw

echo "--- hdfs fsck: /stacksample/raw/questions_sample.tsv ---"
hdfs fsck /stacksample/raw/questions_sample.tsv -files -blocks

echo "--- hdfs fsck: /stacksample/raw/Tags.csv ---"
hdfs fsck /stacksample/raw/Tags.csv -files -blocks

echo "=== [Stage 1] Hoàn tất HDFS Ingest ==="
echo "  - HDFS NameNode Web UI     : http://localhost:9870"
echo "  - YARN ResourceManager UI  : http://localhost:8088"
