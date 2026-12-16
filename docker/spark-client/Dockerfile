# Unified Hadoop 3.3.6 + Spark 3.5.3 + Java 11 + Python 3.10 runtime
# Guarantees identical Java, Python 3.10, pip packages, and Hadoop/Spark CLIs
# across NameNode, DataNode, ResourceManager, NodeManager, and spark-client.

FROM --platform=linux/amd64 apache/hadoop:3.3.6 AS hadoop-dist

FROM --platform=linux/amd64 apache/spark:3.5.3-scala2.12-java11-python3-ubuntu AS spark-dist

FROM --platform=linux/amd64 ubuntu:22.04

USER root

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-11-jdk-headless \
    python3 \
    python3-pip \
    curl \
    procps \
    netcat-openbsd \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/java \
    && ln -sfn "/usr/lib/jvm/java-11-openjdk-$(dpkg --print-architecture)" /opt/java/openjdk

COPY --from=hadoop-dist /opt/hadoop /opt/hadoop
COPY --from=spark-dist /opt/spark /opt/spark

# Configure JAVA_HOME and Java 11 module opens for Hadoop 3.3.6 daemons
RUN sed -i '/^[[:space:]]*export[[:space:]]\+JAVA_HOME=/d' /opt/hadoop/etc/hadoop/hadoop-env.sh && \
    printf '%s\n' \
      'export JAVA_HOME="${JAVA_HOME:-/opt/java/openjdk}"' \
      'export HADOOP_OPTS="${HADOOP_OPTS:-} --add-opens java.base/java.lang=ALL-UNNAMED --add-opens java.base/java.lang.invoke=ALL-UNNAMED --add-opens java.base/java.lang.reflect=ALL-UNNAMED --add-opens java.base/java.io=ALL-UNNAMED --add-opens java.base/java.net=ALL-UNNAMED --add-opens java.base/java.util=ALL-UNNAMED --add-opens java.base/java.util.concurrent=ALL-UNNAMED --add-opens java.base/java.text=ALL-UNNAMED --add-opens java.base/sun.net.dns=ALL-UNNAMED --add-opens jdk.management/com.sun.management.internal=ALL-UNNAMED"' \
      >> /opt/hadoop/etc/hadoop/hadoop-env.sh

RUN mkdir -p \
    /hadoop/dfs/name \
    /hadoop/dfs/data \
    /tmp/hadoop-yarn/nm-local-dir \
    /tmp/hadoop-yarn/logs \
    /opt/hadoop/logs

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir -r /tmp/requirements.txt

COPY docker/entrypoint.sh /usr/local/bin/cluster-entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/cluster-entrypoint.sh && \
    chmod +x /usr/local/bin/cluster-entrypoint.sh

ENV JAVA_HOME=/opt/java/openjdk
ENV HADOOP_HOME=/opt/hadoop
ENV HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop
ENV YARN_CONF_DIR=/opt/hadoop/etc/hadoop
ENV SPARK_HOME=/opt/spark
ENV PYSPARK_PYTHON=/usr/bin/python3
ENV PYSPARK_DRIVER_PYTHON=/usr/bin/python3
ENV PYTHONPATH=/workspace
ENV PATH="/opt/spark/bin:/opt/spark/sbin:/opt/hadoop/bin:/opt/hadoop/sbin:${PATH}"

ENTRYPOINT ["/usr/local/bin/cluster-entrypoint.sh"]
