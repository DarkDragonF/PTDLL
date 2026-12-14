"""Stage 0 (Cục bộ - TV2): Đọc Questions.csv (latin1), lọc câu hỏi mở, lấy mẫu ngẫu nhiên và xuất TSV 1 dòng/bản ghi.

Đầu vào: data/raw/Questions.csv
Đầu ra : data/staged/questions_sample.tsv (header: id, creation_date, score, title, body)
"""

import argparse
from src.common.paths import DEFAULT_SAMPLE_SIZE, DEFAULT_SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 0: Chuẩn bị mẫu TSV từ Questions.csv")
    parser.add_argument("--input", default="data/raw/Questions.csv", help="Đường dẫn tệp Questions.csv gốc")
    parser.add_argument("--output", default="data/staged/questions_sample.tsv", help="Đường dẫn tệp TSV đầu ra")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE, help="Số câu hỏi mẫu cần lấy")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed ngẫu nhiên cố định")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO (TV2):
    # 1. Đọc args.input bằng csv.DictReader với encoding='latin1'
    # 2. Lọc bỏ ClosedDate != 'NA' (hoặc rỗng) và bỏ dòng thiếu Title
    # 3. Dùng Reservoir Sampling với random.Random(args.seed) lấy đúng args.sample_size câu hỏi
    # 4. Thay [\r\n\t]+ bằng khoảng trắng, xuất TSV có header chuẩn:
    #    id\tcreation_date\tscore\ttitle\tbody
    raise NotImplementedError(f"TV2 cần cài đặt Stage 0 (input={args.input}, output={args.output})")


if __name__ == "__main__":
    main()
