# StackSample Topic Clustering on Hadoop Ecosystem (HDFS + YARN + Apache Spark MLlib)

Đồ án môn Big Data — Phân cụm chủ đề các câu hỏi lập trình trong bộ dữ liệu [StackSample (Kaggle)](https://www.kaggle.com/datasets/stackoverflow/stacksample) (CC BY-SA 3.0) bằng hệ sinh thái **Apache Hadoop 3.3.6 (HDFS + YARN)** và **Apache Spark 3.5.3 (Spark SQL + MLlib)**.

---

## 1. Kiến trúc hệ thống & Luồng dữ liệu End-to-End

```text
Kaggle StackSample (Questions.csv ~1.92 GB, Tags.csv ~67 MB)
  │
  ▼ Stage 0 (Local Python - TV2: 00_prepare_sample.py)
  │ Đọc latin1, lọc ClosedDate=='NA', Reservoir Sampling seed=42 -> TSV 1 dòng/bản ghi
data/staged/questions_sample.tsv + data/raw/Tags.csv
  │
  ▼ Stage 1 (HDFS - TV1: scripts/01_hdfs_ingest.sh)
  │ Lưu trữ phân tán theo block 128 MB trên NameNode + DataNode
/stacksample/raw/{questions_sample.tsv, Tags.csv}
  │
  ▼ Stage 2 (Spark on YARN - TV2: 02_spark_preprocess.py)
  │ Spark SQL built-in làm sạch HTML/code, chuẩn hóa c++/c#/.net, RegexTokenizer, lọc size(tokens) >= 3
/stacksample/processed/questions_clean.parquet
  │
  ▼ Stage 3 (Spark MLlib on YARN - TV3: 03_spark_tfidf_kmeans.py)
  │ CountVectorizer -> IDF -> Normalizer(L2) -> KMeans(k-means||, cosine) khảo sát K
/stacksample/features/tfidf_features.parquet + /stacksample/models/* + /stacksample/results/*
  │
  ▼ Stage 4 (Spark on YARN - TV4: 04_spark_eval_tags.py)
  │ Distributed Join với Tags.csv (NO tag leakage), Top-Tags, câu hỏi gần tâm, NMI/ARI/Purity
/stacksample/results/{cluster_top_tags.parquet, cluster_sample_questions.parquet, external_eval_metrics.json}
  │
  ▼ Stage 5 (Local Python - TV5: export_results_from_hdfs.sh + 05_visualize_report.py)
outputs/figures/*.png (300 DPI) + outputs/tables/cluster_profiles.{csv,md}
```

### Kiến trúc cụm Docker (`docker-compose.yml`)
Tất cả 5 container (`namenode`, `datanode`, `resourcemanager`, `nodemanager`, `spark-client`) dùng chung một unified image (`stacksample-hadoop-spark:3.5.3` xây từ `apache/hadoop:3.3.6` + `apache/spark:3.5.3-scala2.12-java11-python3-ubuntu`) để đảm bảo đồng bộ **Java 11**, **Python 3**, các thư viện `requirements.txt` và CLI `hdfs`/`yarn`/`spark-submit` trên toàn cụm.

---

## 2. Phân công thành viên (5 người)

| STT | Thành viên | Vai trò | Nhánh Git | Thành phần phụ trách |
| :---: | :--- | :--- | :--- | :--- |
| **TV1** | **Nguyễn Thái Anh** *(Nhóm trưởng)* | Hạ tầng Docker + HDFS + YARN + Tích hợp | `feat/infra-hadoop-yarn` | `docker-compose.yml`, `docker/`, `configs/`, `scripts/01_hdfs_ingest.sh`, `scripts/run_all_pipeline.sh`, `scripts/check_cluster_health.sh`, `src/common/paths.py`, `tests/test_infra_config.py`, `README.md`, `.gitignore`, `requirements.txt` |
| **TV2** | **Nguyễn Văn Hiếu** | Chuẩn bị dữ liệu & Tiền xử lý Spark | `feat/prep-spark-clean` | `src/prep/00_prepare_sample.py`, `src/spark_jobs/02_spark_preprocess.py`, `tests/test_prep_sample.py`, `tests/test_preprocess_rules.py` |
| **TV3** | **Nguyễn Thế Nguyên** | Spark MLlib (TF-IDF + K-Means) | `feat/mllib-tfidf-kmeans` | `src/spark_jobs/03_spark_tfidf_kmeans.py` |
| **TV4** | **Nguyễn Quang Đức** | Hậu kiểm `Tags.csv` & Đánh giá | `feat/eval-tags-join` | `src/spark_jobs/04_spark_eval_tags.py` |
| **TV5** | **Nguyễn Tài Tân** | Trực quan hóa & Tổng hợp báo cáo | `feat/viz-reporting` | `src/viz/05_visualize_report.py`, `scripts/export_results_from_hdfs.sh`, `outputs/` |

---

## 3. Yêu cầu môi trường & Profile tài nguyên (8 GB vs 16 GB RAM)

- **Docker Desktop** (Windows bật WSL2) hoặc Linux/macOS + Docker Compose v2
- **Hadoop 3.3.6** (HDFS + YARN), **OpenJDK 11**, **Apache Spark 3.5.3**, **Python 3.10/3.11** (cục bộ chạy Python >= 3.10, `numpy<2.0.0` cho `pyspark==3.5.3`)
- **Ổ cứng trống:** Tối thiểu 20 GB

| Thông số | Profile A — Laptop **8 GB RAM** (`configs/profiles/8gb/`) | Profile B — Laptop **16 GB RAM** (Mặc định `configs/`) |
| :--- | :--- | :--- |
| **Quy mô mẫu (`--sample-size`)** | `50000` | `100000` – `200000` |
| **`yarn.nodemanager.resource.memory-mb`** | `4096` | `8192` |
| **`yarn.scheduler.maximum-allocation-mb`** | `3072` | `4096` |
| **`yarn.nodemanager.resource.cpu-vcores`** | `2` | `4` |
| **Spark Driver / Executor** | `--driver-memory 1g`, `1 × 1g` (2 cores, overhead `384m`) | `--driver-memory 2g`, `2 × 2g` (2 cores/exec, overhead `512m`) |
| **`spark.sql.shuffle.partitions`** | `16` | `32` |
| **`vocabSize` TF-IDF** | `10000` | `15000` |

### Cách chuyển đổi Profile khi khởi động Docker Compose
- **Mặc định Profile B (16 GB RAM):**
  ```bash
  docker compose up -d --build
  ```
- **Dùng Profile A (8 GB RAM) trên Windows PowerShell:**
  ```powershell
  $env:YARN_SITE_XML="./configs/profiles/8gb/yarn-site.xml"
  $env:SPARK_DEFAULTS_CONF="./configs/profiles/8gb/spark-defaults.conf"
  docker compose up -d --build
  ```
- **Dùng Profile A (8 GB RAM) trên Linux/macOS/WSL2 Bash:**
  ```bash
  YARN_SITE_XML=./configs/profiles/8gb/yarn-site.xml \
  SPARK_DEFAULTS_CONF=./configs/profiles/8gb/spark-defaults.conf \
  docker compose up -d --build
  ```

---

## 4. Quy trình chạy từng bước (Quickstart)

### Bước 1: Chuẩn bị mã nguồn & môi trường Python cục bộ
```bash
git config --global core.autocrlf input
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS / WSL2: source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Tải StackSample & chạy Stage 0 (tạo mẫu TSV cục bộ)
Đặt `Questions.csv` và `Tags.csv` giải nén từ Kaggle vào `data/raw/`, sau đó chạy:
```bash
# Laptop 16 GB RAM:
python src/prep/00_prepare_sample.py --input data/raw/Questions.csv --output data/staged/questions_sample.tsv --sample-size 100000 --seed 42
# Laptop 8 GB RAM: đổi --sample-size 50000
```

### Bước 3: Khởi động cụm Hadoop + YARN + Spark & kiểm tra sức khỏe
```bash
docker compose up -d --build
docker compose ps
docker exec -it spark-client bash /workspace/scripts/check_cluster_health.sh --smoke-test
```
> Lệnh `--smoke-test` xác minh đồng bộ Python Driver/Executor, đọc-ghi Parquet lên HDFS và chạy thử `Normalizer + KMeans(cosine)` trên YARN.

### Bước 4: Đưa dữ liệu lên HDFS & chạy toàn bộ pipeline trên YARN
```bash
docker exec -it spark-client bash /workspace/scripts/01_hdfs_ingest.sh

# Profile B (16 GB RAM):
docker exec -it spark-client bash /workspace/scripts/run_all_pipeline.sh --profile 16gb --export

# Hoặc Profile A (8 GB RAM):
# docker exec -it spark-client bash /workspace/scripts/run_all_pipeline.sh --profile 8gb --export
```
Có thể chạy từng phần nhờ `--from-stage` / `--to-stage` (ví dụ `--from-stage 3 --to-stage 4 --best-k 12`).

### Bước 5: Trực quan hóa báo cáo (cục bộ) & tắt cụm
```bash
python src/viz/05_visualize_report.py
docker compose down
```
*(Nếu muốn xóa toàn bộ volume HDFS để format sạch từ đầu: `docker compose down -v`.)*

---

## 5. Kiểm tra Web UI & Checklist chụp minh chứng báo cáo

| Dịch vụ | URL trên máy host | Mục cần kiểm tra / chụp ảnh minh chứng |
| :--- | :--- | :--- |
| **HDFS NameNode UI** | http://localhost:9870 | `Live Nodes = 1`, Utilities -> Browse `/stacksample/` và thông tin block 128 MB |
| **YARN ResourceManager UI** | http://localhost:8088 | `Active Nodes = 1`, RAM/vCore đúng profile, các Spark Job trạng thái `SUCCEEDED` |
| **YARN NodeManager UI** | http://localhost:8042 | Trạng thái container thực thi trên NodeManager |
| **Spark Application UI** | http://localhost:4040 | DAG Stages & Executor memory (chụp khi Spark job đang chạy) |

---

## 6. Quy ước đường dẫn HDFS & Schema chuẩn (`src/common/paths.py`)

| Đường dẫn HDFS | Định dạng | Schema cột chuẩn |
| :--- | :--- | :--- |
| `/stacksample/raw/questions_sample.tsv` | TSV (có header) | `id`, `creation_date`, `score`, `title`, `body` |
| `/stacksample/raw/Tags.csv` | CSV (có header) | `Id`, `Tag` |
| `/stacksample/processed/questions_clean.parquet` | Parquet | `id`, `title`, `clean_text`, `tokens` (`array<string>`), `token_count` (`int >= 3`) |
| `/stacksample/features/tfidf_features.parquet` | Parquet | `id`, `title`, `tokens`, `raw_features`, `tfidf_raw`, `features` (L2-normalized) |
| `/stacksample/models/{cv_model,idf_model,kmeans_k{K}}` | Spark ML Model | Mô hình CountVectorizer, IDF, KMeans |
| `/stacksample/results/cluster_assignments.parquet` | Parquet | `id`, `title`, `cluster_id`, `dist_to_centroid` |
| `/stacksample/results/metrics_summary.csv` | CSV | `experiment`, `k`, `training_cost`, `silhouette_cosine`, `runtime_sec` |
| `/stacksample/results/cluster_top_terms.parquet` | Parquet | `cluster_id`, `cluster_size`, `top_terms`, `top_weights` |
| `/stacksample/results/cluster_top_tags.parquet` | Parquet | `cluster_id`, `tag`, `tag_count`, `tag_ratio_in_cluster`, `rank` |
| `/stacksample/results/cluster_sample_questions.parquet` | Parquet | `cluster_id`, `id`, `title`, `dist_to_centroid`, `tags`, `rank` |
| `/stacksample/results/external_eval_metrics.json` | JSON | `n_single_label_eval`, `top_tags_used`, `purity`, `nmi`, `ari`, `v_measure` |

---

## 7. Xử lý sự cố thường gặp & Quy trình Git

| Lỗi thường gặp | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| **Container YARN thoát `Exit Code 137`** | Vượt RAM Docker/YARN cấp phát | Chuyển sang Profile A (`8gb`), dùng mẫu `50000`, kiểm tra RAM WSL2 `.wslconfig` |
| **Lỗi `$'\r': command not found`** | File `.sh` bị Windows lưu dạng CRLF | Bật `git config core.autocrlf input` hoặc chạy `sed -i 's/\r$//' scripts/*.sh` |
| **`AttributeError: np.NaN` ở PySpark** | Cài nhầm `numpy >= 2.0` | Cài đúng `requirements.txt` (`numpy>=1.26.0,<2.0.0`) |
| **Xung đột cổng `9870` / `8088`** | Tiến trình Docker cũ đang chạy | Chạy `docker compose down` trước khi khởi động lại |

### Quy ước nhánh Git & Kiểm thử
- Không commit `data/raw/*`, `data/staged/*`, `outputs/hdfs_exports/*`, `*.parquet`, `.venv/`.
- Mỗi thành viên code trên nhánh `feat/...` riêng và mở Pull Request vào `main`.
- Chạy kiểm thử hạ tầng cục bộ trước khi push:
  ```bash
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
