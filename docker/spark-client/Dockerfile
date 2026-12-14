# Khung Dockerfile cho spark-client (Spark 3.5.3 + Hadoop client conf + Python 3)
# TODO (TV1): Kiểm tra phiên bản Java (OpenJDK 11) và Python khớp giữa spark-client và nodemanager.
FROM apache/spark:3.5.3-python3

USER root

WORKDIR /workspace

# Cài đặt thư viện Python cần thiết từ requirements.txt
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Thư mục chứa file cấu hình Hadoop/YARN được mount từ ./configs/
RUN mkdir -p /opt/hadoop/etc/hadoop

ENV HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop
ENV YARN_CONF_DIR=/opt/hadoop/etc/hadoop
ENV PYTHONPATH=/workspace
