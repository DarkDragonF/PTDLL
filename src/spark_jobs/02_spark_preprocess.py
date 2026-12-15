"""Stage 2 — Chuẩn hóa câu hỏi bằng Spark SQL và Spark ML."""

import argparse
import json
import sys
from pathlib import Path

from pyspark.ml.feature import RegexTokenizer, StopWordsRemover
from pyspark.sql import SparkSession, functions as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import (
    HDFS_PROCESSED_CLEAN_PARQUET,
    HDFS_RAW_QUESTIONS_TSV,
    MIN_TOKEN_COUNT,
)

FORUM_WORDS = (
    "question problem error issue code using help want need try trying work "
    "working way thanks please anyone know like get use make file value data line"
).split()

TECH_WORDS = (
    (r"\bc\+\+", "cpp"), (r"\bc#", "csharp"), (r"\bf#", "fsharp"),
    (r"\basp\.net\b", "aspnet"), (r"\.net\b", "dotnet"),
    (r"\bnode\.js\b", "nodejs"), (r"\breact\.js\b", "reactjs"),
    (r"\bvue\.js\b", "vuejs"), (r"\bobjective-c\b", "objectivec"),
)


def clean_body(body):
    text = F.coalesce(body, F.lit(""))
    for pattern in (
        r"(?is)<pre\b[^>]*>\s*<code\b[^>]*>.*?</code>\s*</pre>",
        r"(?is)<code\b[^>]*>.*?</code>",
        r"<[^>]+>",
    ):
        text = F.regexp_replace(text, pattern, " ")
    for entity, char in (("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'),
                         ("&#39;", "'"), ("&amp;", "&"), ("&nbsp;", " ")):
        text = F.regexp_replace(text, entity, char)
    text = F.regexp_replace(text, r"(?i)https?://\S+", " ")
    return F.concat_ws(" ", F.slice(F.split(F.trim(text), r"\s+"), 1, 150))


def preprocess(frame, min_tokens=MIN_TOKEN_COUNT):
    if min_tokens < MIN_TOKEN_COUNT:
        raise ValueError(f"min_tokens phải >= {MIN_TOKEN_COUNT}")
    valid = frame.select(
        F.col("id").cast("long").alias("id"), "title", "body"
    ).where(F.col("id").isNotNull() & (F.length(F.trim("title")) > 0))

    text = F.lower(F.concat_ws(" ", "title", "title", clean_body(F.col("body"))))
    for pattern, word in TECH_WORDS:
        text = F.regexp_replace(text, pattern, f" {word} ")
    normalized = valid.select(
        "id", "title", F.trim(F.regexp_replace(text, r"\s+", " ")).alias("clean_text")
    )
    tokenizer = RegexTokenizer(inputCol="clean_text", outputCol="raw_tokens",
                               pattern="[^a-zA-Z0-9_]+", minTokenLength=2)
    remover = StopWordsRemover(
        inputCol="raw_tokens", outputCol="filtered",
        stopWords=StopWordsRemover.loadDefaultStopWords("english") + FORUM_WORDS,
    )
    words = remover.transform(tokenizer.transform(normalized))
    tokens = F.filter("filtered", lambda x: (F.length(x) <= 30) & ~x.rlike("^[0-9]+$"))
    return (words.select("id", "title", "clean_text", tokens.alias("tokens"))
            .withColumn("token_count", F.size("tokens"))
            .where(F.col("token_count") >= min_tokens))


def run(spark, source, target, min_tokens=MIN_TOKEN_COUNT):
    raw = spark.read.csv(source, sep="\t", header=True, inferSchema=False,
                         quote="", mode="FAILFAST")
    clean = preprocess(raw, min_tokens).cache()
    try:
        stats = clean.agg(
            F.count("*").alias("kept"),
            F.min("token_count").alias("min_tokens"),
            F.avg("token_count").alias("avg_tokens"),
            F.max("token_count").alias("max_tokens"),
        ).first().asDict()
        stats["input"] = raw.count()
        stats["removed"] = stats["input"] - stats["kept"]
        clean.write.mode("overwrite").parquet(target)
        return stats
    finally:
        clean.unpersist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=HDFS_RAW_QUESTIONS_TSV)
    parser.add_argument("--output", default=HDFS_PROCESSED_CLEAN_PARQUET)
    parser.add_argument("--min-tokens", type=int, default=MIN_TOKEN_COUNT)
    args = parser.parse_args()
    spark = SparkSession.builder.appName("StackSample-Preprocess").getOrCreate()
    try:
        print("Stage 2 EDA", json.dumps(run(spark, args.input, args.output, args.min_tokens)))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
