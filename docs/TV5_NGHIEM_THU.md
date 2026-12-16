# NGHIỆM THU NHIỆM VỤ THÀNH VIÊN 5

## 1. Thông tin thành viên

- Họ và tên: Nguyễn Tài Tân
- Thành viên: TV5
- Dự án: StackSample Topic Clustering on Hadoop Ecosystem
- Vai trò: Trực quan hóa và tổng hợp báo cáo
- Nhánh Git: `feat/viz-reporting` (cập nhật hoàn thiện Stage 5 theo quy ước `HUONG_DAN`)

## 2. Mục tiêu nhiệm vụ

Xây dựng Stage 5 nhằm chuyển đổi kết quả phân cụm câu hỏi lập trình từ Hadoop HDFS và Apache Spark thành bộ biểu đồ 300 DPI tiếng Việt, bảng hồ sơ cụm và bảng tổng hợp chỉ số đánh giá phục vụ báo cáo Word.

## 3. Công nghệ sử dụng

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- PyArrow
- Apache Spark
- Hadoop HDFS

## 4. Các chức năng triển khai

### 4.1. Xuất dữ liệu từ HDFS (`scripts/export_results_from_hdfs.sh`)

- Kiểm tra sẵn có CLI `hdfs` và `spark-submit`.
- Kiểm tra sự tồn tại trên HDFS của 5 tệp trong `/stacksample/results/` cùng `/stacksample/features/tfidf_features.parquet`.
- Kéo `metrics_summary.csv` (tự nhận diện thư mục `-getmerge` hoặc tệp đơn `-get`), `cluster_top_terms.parquet`, `cluster_top_tags.parquet`, `cluster_sample_questions.parquet`, `external_eval_metrics.json` về `outputs/hdfs_exports/`.
- Gọi `src/viz/export_svd_sample.py` trích mẫu mặc định **5.000** vector TF-IDF thưa (hỗ trợ chỉnh qua `SVD_SAMPLE_SIZE`) lưu thành `svd_sample.jsonl`.

### 4.2. Đọc và kiểm tra dữ liệu (`load_data`)

- Đọc CSV, Parquet và JSON.
- Kiểm tra sự tồn tại của tệp và đầy đủ schema cột chuẩn trước khi trực quan hóa.

### 4.3. Elbow và Silhouette (`fig_elbow_silhouette.png`)

- Biểu diễn Training Cost (Elbow) và Silhouette Score (Cosine) theo các giá trị `K` của `KMeans`, đánh dấu giá trị `K` đạt Silhouette cao nhất.

### 4.4. Phân bố kích thước cụm (`fig_cluster_sizes.png`)

- Vẽ biểu đồ **thanh ngang** (`barh`) thể hiện số lượng và tỷ lệ phần trăm câu hỏi trong từng cụm để nhận diện mức độ cân bằng cụm.

### 4.5. Heatmap các tag đặc trưng (`fig_cluster_tag_heatmap.png`)

- Biểu diễn tỷ lệ xuất hiện của **Top-10** tag lập trình phổ biến nhất (tùy chỉnh qua `--top-tags-heatmap`) qua toàn bộ `K` cụm.
- Các ô không nằm trong Top-N được mask riêng thay vì điền mặc định bằng 0, đồng thời giữ đủ hàng cho mọi cụm.

### 4.6. Truncated SVD 2D (`fig_svd_2d.png`)

- Kết hợp vector TF-IDF và nhãn cụm thông qua `id` bằng `xxhash64(id, seed)`.
- Lấy mẫu mặc định 5.000 vector và lưu dưới dạng thưa (`svd_sample.jsonl`).
- Dùng `TruncatedSVD(n_components=2, random_state=42)` giảm chiều xuống không gian 2D và vẽ scatter plot theo cụm.

### 4.7. Tổng hợp hồ sơ cụm (`cluster_profiles.csv` và `cluster_profiles.md`)

Xuất bảng hồ sơ `K` cụm với đúng 6 cột chuẩn:
- `cluster_id`
- `cluster_size`
- `pct`
- `top_10_terms`
- `top_5_tags`
- `sample_titles`

### 4.8. Tổng hợp chỉ số đánh giá (`algorithm_comparison.csv` và `evaluation_summary.csv`)

- `algorithm_comparison.csv`: so sánh `KMeans` theo các giá trị `K` và `BisectingKMeans` (Training Cost, Cosine Silhouette, thời gian chạy `runtime_sec`).
- `evaluation_summary.csv`: tổng hợp `n_single_label_eval`, `top_tags_used`, `purity`, `nmi`, `ari`, `v_measure`.

## 5. Kiến trúc xử lý

```text
HDFS (/stacksample/results/* & /stacksample/features/tfidf_features.parquet)
  -> scripts/export_results_from_hdfs.sh + src/viz/export_svd_sample.py
  -> outputs/hdfs_exports/
  -> src/viz/05_visualize_report.py (Validation -> 4 biểu đồ 300 DPI -> Cluster Profiles -> Evaluation Tables)
  -> outputs/figures/*.png & outputs/tables/*.{csv,md}
```

## 6. Hướng dẫn thực thi

### 6.1. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

### 6.2. Xuất dữ liệu từ HDFS

```bash
docker exec spark-client bash /workspace/scripts/export_results_from_hdfs.sh
```

### 6.3. Chạy Stage 5

```bash
python src/viz/05_visualize_report.py
```

### 6.4. Kiểm thử

```bash
python -m pytest -v tests/test_stage5_viz.py
# Hoặc bằng unittest:
python -m unittest tests/test_stage5_viz.py -v
```

## 7. Kết quả trực quan hóa (sinh sau khi chạy dữ liệu thật)

> **Ghi chú:** Các ảnh PNG và bảng CSV/Markdown dưới đây sẽ được sinh vào `outputs/figures/` và `outputs/tables/` sau khi chạy trọn bộ pipeline trên dữ liệu StackSample thật (hiện nhánh `main` chưa lưu file kết quả chạy thật).

### 7.1. Elbow và Silhouette
- `outputs/figures/fig_elbow_silhouette.png`

### 7.2. Phân bố kích thước cụm
- `outputs/figures/fig_cluster_sizes.png`

### 7.3. Heatmap các tag
- `outputs/figures/fig_cluster_tag_heatmap.png`

### 7.4. Truncated SVD 2D
- `outputs/figures/fig_svd_2d.png`

### 7.5. Các bảng kết quả
- `outputs/tables/cluster_profiles.csv`
- `outputs/tables/cluster_profiles.md`
- `outputs/tables/algorithm_comparison.csv`
- `outputs/tables/evaluation_summary.csv`

## 8. Kiểm thử và nghiệm thu

| Nội dung | Trạng thái |
|---|---|
| Kiểm tra cú pháp Python (`py_compile`) | Đã xác nhận (Pass) |
| Kiểm tra cú pháp & định dạng LF (`export_results_from_hdfs.sh`) | Đã xác nhận (Pass) |
| Đọc CSV, Parquet, JSON và kiểm tra lỗi thiếu tệp/thiếu cột | Đã xác nhận qua `test_stage5_viz.py` (Pass) |
| Sinh 4 biểu đồ tiếng Việt chuẩn 300 DPI trên dữ liệu giả lập | Đã xác nhận qua `test_stage5_viz.py` (Pass) |
| Kiểm thử tổng hợp `cluster_profiles.{csv,md}` và `evaluation_summary.csv` | Đã xác nhận qua `test_stage5_viz.py` (Pass) |
| Kiểm thử `export_svd_sample.py` trên Spark local | Chờ môi trường có PySpark (đã chuẩn bị `TestExportSvdSpark`) |
| Chạy tích hợp trên dữ liệu StackSample thực tế từ HDFS | Chờ chạy toàn tuyến trên cụm Docker |
