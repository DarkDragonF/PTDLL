
# NGHIỆM THU NHIỆM VỤ THÀNH VIÊN 5

## 1. Thông tin thành viên

- Họ và tên: Nguyễn Tài Tân
- Thành viên: TV5
- Dự án: StackSample Topic Clustering on Hadoop Ecosystem
- Vai trò: Trực quan hóa và tổng hợp báo cáo
- Nhánh Git: feat/viz-reporting

## 2. Mục tiêu nhiệm vụ

Xây dựng Stage 5 nhằm chuyển đổi kết quả phân cụm
câu hỏi lập trình từ Hadoop HDFS và Apache Spark
thành các biểu đồ, bảng thống kê và dữ liệu phục vụ
phân tích, báo cáo và đánh giá mô hình.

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

### 4.1. Xuất dữ liệu từ HDFS

Hoàn thiện script export_results_from_hdfs.sh
để kiểm tra sự tồn tại của dữ liệu đầu vào và
xuất kết quả phân cụm về máy cục bộ.

### 4.2. Đọc và kiểm tra dữ liệu

Hỗ trợ đọc CSV, Parquet và JSON.
Kiểm tra sự tồn tại của các file và schema dữ liệu
trước khi thực hiện trực quan hóa.

### 4.3. Elbow và Silhouette

Biểu diễn Training Cost và Silhouette Score
theo các giá trị K được khảo sát.

Hỗ trợ đánh giá và lựa chọn số lượng cụm phù hợp.

### 4.4. Phân bố kích thước cụm

Thống kê số lượng và tỷ trọng câu hỏi
thuộc từng cụm.

Hỗ trợ nhận diện tình trạng mất cân bằng cụm.

### 4.5. Heatmap các tag đặc trưng

Biểu diễn tỷ lệ xuất hiện của các tag lập trình
trong từng cụm, hỗ trợ xác định chủ đề.

Các ô không có dữ liệu Top-N không được mặc định
là tỷ lệ bằng 0.

### 4.6. Truncated SVD

Kết hợp vector TF-IDF và nhãn cụm thông qua ID.

Lấy mẫu tối đa 3000 vector và lưu dưới dạng thưa.

Sử dụng Truncated SVD để giảm chiều dữ liệu
xuống không gian hai chiều.

Trực quan hóa các cụm bằng Scatter Plot.

### 4.7. Tổng hợp hồ sơ cụm

Tổng hợp các thông tin:

- Mã cụm
- Kích thước cụm
- Tỷ trọng
- Từ khóa đặc trưng
- Tag phổ biến
- Câu hỏi đại diện

Xuất kết quả dưới dạng CSV và Markdown.

### 4.8. Tổng hợp chỉ số đánh giá

Tổng hợp kết quả so sánh thuật toán và các chỉ số:

- Training Cost
- Silhouette Score
- Runtime
- Purity
- NMI
- ARI
- V-measure

Các chỉ số đánh giá ngoài được tính trên
tập con có nhãn tham chiếu đơn.

## 5. Kiến trúc xử lý

HDFS
  -> Export results
  -> Local data validation
  -> Visualization and dimensionality reduction
  -> Cluster profiling
  -> Evaluation summary
  -> PNG, CSV and Markdown reports

## 6. Hướng dẫn thực thi

### 6.1. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

Môi trường Python cục bộ phải sử dụng các phiên bản
NumPy và PyArrow tương thích.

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
python tests/test_visualization.py
python tests/test_stage5_pipeline.py
```

## 7. Kết quả trực quan hóa

### 7.1. Elbow và Silhouette

![Elbow and Silhouette](../outputs/figures/fig_elbow_silhouette.png)

### 7.2. Phân bố kích thước cụm

![Cluster Sizes](../outputs/figures/fig_cluster_sizes.png)

### 7.3. Heatmap các tag

![Tag Heatmap](../outputs/figures/fig_cluster_tag_heatmap.png)

### 7.4. Truncated SVD 2D

![SVD Visualization](../outputs/figures/fig_svd_2d.png)

### 7.5. Các bảng kết quả

- [Cluster Profiles CSV](../outputs/tables/cluster_profiles.csv)
- [Cluster Profiles Markdown](../outputs/tables/cluster_profiles.md)
- [Algorithm Comparison](../outputs/tables/algorithm_comparison.csv)
- [Evaluation Summary](../outputs/tables/evaluation_summary.csv)

## 8. Kiểm thử và nghiệm thu

| Nội dung | Trạng thái |
|---|---|
| Kiểm tra cú pháp Python | Chưa xác nhận |
| Đọc CSV, Parquet và JSON | Chưa xác nhận |
| Kiểm thử ba biểu đồ cơ bản | Chưa xác nhận |
| Kiểm thử SVD | Chưa xác nhận |
| Kiểm tra ảnh 300 DPI | Chưa xác nhận |
| Kiểm tra tổng hợp hồ sơ cụm | Chưa xác nhận |
| Kiểm thử pipeline giả lập | Chưa xác nhận |
| Kiểm thử dữ liệu thực tế | Chưa xác nhận |

## 9. Ưu điểm

- Tự động hóa quy trình trực quan hóa kết quả.
- Hạn chế bộ nhớ bằng vector thưa và lấy mẫu.
- Biểu đồ 300 DPI phục vụ báo cáo.
- Hỗ trợ kiểm thử độc lập bằng dữ liệu giả lập.
- Hỗ trợ giải thích chủ đề của các cụm.

## 10. Hạn chế

- Phụ thuộc kết quả Stage 3 và Stage 4.
- SVD hai chiều có thể làm mất thông tin.
- Tags chỉ được sử dụng để hậu kiểm và giải thích.
- Kết quả trực quan phụ thuộc chất lượng phân cụm.
- Tập mẫu SVD có thể không đại diện đầy đủ
  cho tất cả các cụm.

## 11. Kết luận

Stage 5 được xây dựng nhằm hoàn thiện công đoạn
trực quan hóa và phân tích kết quả của hệ thống
phân cụm câu hỏi lập trình trên hệ sinh thái Hadoop
và Apache Spark.

Trạng thái nghiệm thu cuối cùng được xác định
dựa trên kết quả kiểm thử và chạy dữ liệu thực tế.
