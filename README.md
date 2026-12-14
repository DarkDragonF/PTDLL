# StackSample Topic Clustering on Hadoop Ecosystem (HDFS + YARN + Apache Spark MLlib)

Đồ án môn Big Data — Phân cụm chủ đề các câu hỏi lập trình trong bộ dữ liệu [StackSample (Kaggle)](https://www.kaggle.com/datasets/stackoverflow/stacksample) bằng hệ sinh thái **Apache Hadoop (HDFS + YARN)** và **Apache Spark MLlib**.

## 1. Phân công thành viên (5 người)

| STT | Thành viên | Vai trò | Nhánh Git | Thành phần phụ trách |
| :---: | :--- | :--- | :--- | :--- |
| **TV1** | **Nguyễn Thái Anh** *(Nhóm trưởng)* | Hạ tầng & Tích hợp | `feat/infra-hadoop-yarn` | `docker-compose.yml`, `docker/`, `configs/`, `scripts/`, `src/common/paths.py`, `README.md` |
| **TV2** | **Nguyễn Văn Hiếu** | Chuẩn bị & Tiền xử lý | `feat/prep-spark-clean` | `src/prep/00_prepare_sample.py`, `src/spark_jobs/02_spark_preprocess.py`, `tests/` |
| **TV3** | **Nguyễn Thế Nguyên** | Spark MLlib (TF-IDF + K-Means) | `feat/mllib-tfidf-kmeans` | `src/spark_jobs/03_spark_tfidf_kmeans.py` |
| **TV4** | **Nguyễn Quang Đức** | Hậu kiểm `Tags.csv` & Đánh giá | `feat/eval-tags-join` | `src/spark_jobs/04_spark_eval_tags.py` |
| **TV5** | **Nguyễn Tài Tân** | Trực quan hóa & Tổng hợp | `feat/viz-reporting` | `src/viz/05_visualize_report.py`, `scripts/export_results_from_hdfs.sh`, `outputs/` |

## 2. Yêu cầu môi trường
- **Docker Desktop** (Windows bật WSL2) hoặc Linux/macOS + Docker Compose
- **Hadoop 3.3.6** (HDFS + YARN), **Java 11**, **Apache Spark 3.5.3**, **Python 3.10/3.11**
- RAM tối thiểu **8 GB** (mẫu 50.000 câu hỏi), khuyến nghị **16 GB** (mẫu 100.000–200.000 câu hỏi)

## 3. Quy trình chạy nhanh (Quickstart)

```bash
# 1. Cài đặt môi trường Python cục bộ
git config --global core.autocrlf input
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1 | Linux/WSL2: source .venv/bin/activate
pip install -r requirements.txt

# 2. Tải Questions.csv và Tags.csv từ Kaggle vào data/raw/
#    Sau đó chạy Stage 0 tạo mẫu TSV 1 dòng/bản ghi
python src/prep/00_prepare_sample.py --input data/raw/Questions.csv --output data/staged/questions_sample.tsv --sample-size 100000 --seed 42

# 3. Khởi động cụm Hadoop + YARN + Spark trên Docker
docker compose up -d --build
# Kiểm tra Web UI:
# - HDFS NameNode: http://localhost:9870
# - YARN ResourceManager: http://localhost:8088

# 4. Đưa dữ liệu lên HDFS và chạy toàn bộ pipeline trên YARN
docker exec -it spark-client bash /workspace/scripts/01_hdfs_ingest.sh
docker exec -it spark-client bash /workspace/scripts/run_all_pipeline.sh

# 5. Kéo kết quả tổng hợp về và vẽ biểu đồ báo cáo
bash scripts/export_results_from_hdfs.sh
python src/viz/05_visualize_report.py
```

## 4. Quy ước nhánh Git
- Không commit dữ liệu thô (`data/raw/*`, `data/staged/*`), file Parquet lớn hoặc `.venv/`.
- Mỗi thành viên tạo nhánh `feat/...` từ `main`, viết code theo đúng đường dẫn HDFS và schema trong `src/common/paths.py`, chạy kiểm thử trước khi mở Pull Request.
