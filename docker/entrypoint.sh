#!/usr/bin/env bash
set -euo pipefail

mkdir -p \
  /hadoop/dfs/name \
  /hadoop/dfs/data \
  /tmp/hadoop-yarn/nm-local-dir \
  /tmp/hadoop-yarn/logs \
  /opt/hadoop/logs

if [ "${1:-}" = "hdfs" ] && [ "${2:-}" = "namenode" ]; then
  if [ ! -f /hadoop/dfs/name/current/VERSION ]; then
    echo "[entrypoint] Formatting HDFS NameNode in /hadoop/dfs/name ..."
    hdfs namenode -format -force -nonInteractive
  fi
fi

exec "$@"
