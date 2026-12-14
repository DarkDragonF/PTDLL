"""Stage 2 (Spark trên YARN - TV2): Tiền xử lý văn bản lập trình bằng Spark SQL built-in functions.

Đầu vào: /stacksample/raw/questions_sample.tsv
Đầu ra : /stacksample/processed/questions_clean.parquet
         (id, title, clean_text, tokens, token_count >= 3)
"""

import argparse
from src.common.paths import (
    HDFS_PROCESSED_CLEAN_PARQUET,
    HDFS_RAW_QUESTIONS_TSV,
    MIN_TOKEN_COUNT,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Tiền xử lý văn bản trên Spark/YARN")
    parser.add_argument("--input", default=HDFS_RAW_QUESTIONS_TSV)
    parser.add_argument("--output", default=HDFS_PROCESSED_CLEAN_PARQUET)
    parser.add_argument("--min-tokens", type=int, default=MIN_TOKEN_COUNT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO (TV2):
    # 1. Khởi tạo SparkSession (appName="StackSample-Preprocess")
    # 2. Đọc TSV từ args.input (sep="\t", header=True)
    # 3. Dùng regexp_replace (KHÔNG dùng Python UDF):
    #    - Xóa <pre><code>...</code></pre>, <code>...</code>, thẻ HTML, URL
    #    - Lặp Title 2 lần + tối đa 150 từ đầu của Body sạch -> lower()
    #    - Chuẩn hóa: c++->cpp, c#->csharp, f#->fsharp, asp.net->aspnet, .net->dotnet, node.js->nodejs
    # 4. Dùng RegexTokenizer + StopWordsRemover (tiếng Anh + stopword diễn đàn)
    # 5. Lọc token số thuần / >30 ký tự, và BẮT BUỘC lọc size(tokens) >= args.min_tokens (3)
    # 6. Ghi Parquet ra args.output
    raise NotImplementedError(f"TV2 cần cài đặt Stage 2 (input={args.input}, output={args.output})")


if __name__ == "__main__":
    main()
