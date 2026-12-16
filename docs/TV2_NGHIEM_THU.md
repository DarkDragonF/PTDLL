# Nghiệm thu TV2 · Nguyễn Văn Hiếu

## Từ CSV đến dữ liệu phân cụm

Với [StackSample](https://www.kaggle.com/datasets/stackoverflow/stacksample), Stage 0 đọc 1.264.216 bản ghi Latin-1, loại 55.959 câu đã đóng. Trong 1.208.257 câu còn lại, không có câu thiếu tiêu đề. Reservoir Sampling với seed 42 lấy 100.000 câu trong một lượt đọc, mỗi câu hợp lệ có xác suất được chọn bằng 100.000 / 1.208.257. TSV giữ nguyên HTML và thay các ký tự xuống dòng, tab bằng khoảng trắng.

Stage 2 bỏ khối mã, thẻ HTML và URL trong nội dung, lấy tối đa 150 từ đầu, ghép với tiêu đề lặp hai lần rồi chuẩn hóa các từ khóa lập trình. Spark tách token, lọc từ dừng, số thuần và token dài hơn 30 ký tự. Cột `tokens` là đầu vào của Stage 3. Sau khi áp dụng từ điển, cần kiểm tra vector 0 trước khi tính khoảng cách cosine.

## Xem lại kết quả

Mở [TV2_EDA.ipynb](TV2_EDA.ipynb) trong VS Code hoặc Jupyter với Python 3.11. DuckDB và ipykernel là hai gói tùy chọn cho EDA cục bộ. Cài bằng `pip install duckdb ipykernel` rồi chọn **Run All**. Cụm Spark/Docker không cần hai gói này và `requirements.txt` không liệt kê chúng. Thư mục `data/staged` cần có `questions_sample.tsv` và thư mục `questions_clean.parquet` với các tệp `part-*.parquet`. Dữ liệu được lưu cục bộ và không nằm trong Git.

### Bảng 3.1 và Hình 3.2

Đặt `Questions.csv` và `Tags.csv` của StackSample trong `data/raw/` để mục 06 thống kê hai tệp gốc. Notebook đếm mỗi bản ghi CSV nhiều dòng như một câu hỏi. Khi thiếu Tags.csv, ô này hướng dẫn bổ sung tệp và bỏ qua thống kê thẻ. Các mục khác vẫn chạy với TSV và Parquet đã có.

- Hình 3.2a ở mục 04 biểu diễn số token của 99.998 câu sau tiền xử lý.
- Hình 3.2b ở mục 06 xếp hạng 20 thẻ theo lượt gắn trên toàn bộ Tags.csv. Sau khi loại thẻ null, trống hoặc NA, còn 3.750.906 trong 3.750.994 dòng, gồm 37.035 thẻ khác nhau trên 1.264.216 ID câu hỏi. Trung bình mỗi câu có thẻ nhận 2,967 lượt gắn.
- Top-20 token ở mục 05 đếm từ trong văn bản mẫu. Thẻ chỉ dùng để mô tả dữ liệu trong notebook, không đưa vào đặc trưng phân cụm.

### Chạy notebook bằng Docker

Nếu kernel Windows khởi động chậm, có thể chạy trọn notebook trong Docker. Từ PowerShell ở thư mục gốc repo, chạy lệnh dưới đây. Kết quả HTML được lưu ở `data/staged/TV2_EDA.html`. Cần kết nối mạng để tải image và thư viện.

```powershell
docker run --rm -v "${PWD}:/workspace:ro" -v "${PWD}/data/staged:/out" -w /workspace python:3.11-slim sh -c "pip install -q duckdb ipykernel nbconvert && python -m nbconvert --execute --to html --no-input --ExecutePreprocessor.timeout=180 --output-dir=/out docs/TV2_EDA.ipynb"
```

Để kiểm tra tương tác, đổi `qid` ở mục 02 rồi chạy lại ô đó. Ví dụ ID 25556970 có 25 token. Từ `fortify` xuất hiện ba lần, gồm hai lần trong tiêu đề lặp và một lần trong nội dung.

## Số liệu đối chiếu

| Chỉ tiêu | Kết quả |
|---|---:|
| Số câu trong TSV | 100.000 |
| Số câu trong Parquet | 99.998 |
| ID bị loại | 4843640, 17421000 |
| Số ID trùng hoặc thiếu | 0 |
| Số câu có token_count sai độ dài mảng hoặc dưới 3 | 0 |
| Số token nhỏ nhất / trung vị / trung bình | 3 / 42 / 46,25 |
| Phân vị 95 / lớn nhất | 84 / 680 |

Ít nhất 95% câu có tối đa 84 token. Mức tối đa 680 vẫn có thể xảy ra vì một từ phân tách theo khoảng trắng có thể tạo nhiều token và giới hạn 150 từ chỉ áp dụng cho nội dung. Tần suất token tính cả những lần lặp trong một câu.

## Kiểm thử

Trong môi trường đã cài PySpark 3.5.3, Java 11, NumPy và pytest, chạy từ thư mục gốc dự án.

```sh
python -m pytest -v tests/test_prep_sample.py tests/test_preprocess_rules.py
```

Cả 8 trường hợp đều đạt trên Spark Local. Bộ test bao gồm CSV nhiều dòng, khả năng tái lập mẫu, bảo vệ đầu ra khi kích thước mẫu sai, chuẩn hóa từ khóa, giới hạn văn bản và đọc lại Parquet.

## Nghiệm thu Stage 2 trên HDFS và YARN

Đã chạy mã nguồn Stage 2 ở commit `0ef2cbe` trên cụm Docker riêng một NodeManager, Hadoop 3.3.6, Spark 3.5.3, Java 11, cấu hình 8 GB. Cụm sử dụng 1 executor, 2 core, bộ nhớ driver và executor mỗi bên 1 GB. Mẫu 100.000 câu được giữ nguyên để so sánh với Spark Local.

| Bằng chứng | Kết quả |
|---|---|
| Ứng dụng | StackSample-Preprocess |
| YARN Application ID | `application_1797280102133_0001` |
| Trạng thái | FINISHED / SUCCEEDED |
| HDFS đầu vào | `/stacksample/raw/questions_sample.tsv` |
| HDFS đầu ra | `/stacksample/processed/questions_clean.parquet` |
| Số ID khác nhau trong mỗi kết quả | 99.998 |
| Bản ghi khác giữa hai lần chạy | 0 |

Để đối chiếu, tải Parquet từ HDFS sang thư mục riêng và nối ngoài toàn phần theo `id` với bản Local. Đếm ID chỉ có ở một phía và các cặp khác nhau ở `title`, `clean_text`, `tokens` (kể cả thứ tự) hoặc `token_count`.

**Phạm vi** · Cụm thử nghiệm dùng image tạm chỉ cài NumPy 1.24.4 cho Python 3.8.10 của image Spark gốc, kiểm tra sức khỏe qua tên dịch vụ `resourcemanager:8088` và `nodemanager:8042`, không công bố cổng ra máy chủ. Địa chỉ localhost:8088 từng trả về lỗi từ chối kết nối. Nhóm cần đồng bộ phiên bản Python với các thư viện trong requirements.txt khi build image chung. Lần thử chỉ chạy Stage 2, chưa bao gồm Tags.csv, mô hình hay các bước đánh giá của thành viên khác.

Khi TSV đã ở đúng đường dẫn HDFS, chạy trong spark-client của cụm thử nghiệm có cấu hình Spark trên YARN. Lệnh sẽ ghi đè thư mục Parquet đích của Stage 2.

```sh
spark-submit --master yarn --deploy-mode client /workspace/src/spark_jobs/02_spark_preprocess.py
hdfs dfs -ls /stacksample/processed/questions_clean.parquet
```
