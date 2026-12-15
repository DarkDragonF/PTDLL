"""Stage 0 — Lấy mẫu đều từ Questions.csv trong một lượt đọc."""

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

# Cho phép chạy trực tiếp bằng python src/prep/00_prepare_sample.py.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import (
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SEED,
    LOCAL_RAW_QUESTIONS_CSV,
    LOCAL_STAGED_QUESTIONS_TSV,
)

FIELDS = ("Id", "CreationDate", "Score", "Title", "Body")
HEADER = "id\tcreation_date\tscore\ttitle\tbody"
BREAKS = re.compile(r"[\r\n\t]+")


def prepare_sample(source, target, sample_size=DEFAULT_SAMPLE_SIZE, seed=DEFAULT_SEED):
    if sample_size <= 0:
        raise ValueError("sample_size phải dương")
    if Path(source).resolve() == Path(target).resolve():
        raise ValueError("Đầu ra trùng với dữ liệu gốc")

    rng = random.Random(seed)
    sample = []
    total = closed = missing_title = eligible = 0
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    with open(source, encoding="latin1", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        missing = set(FIELDS + ("ClosedDate",)).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Thiếu cột CSV: {sorted(missing)}")

        for row in reader:
            total += 1
            if None in row or None in row.values():
                raise ValueError(f"Sai số cột CSV ở dòng {reader.line_num}")
            if row["ClosedDate"].strip() not in ("NA", ""):
                closed += 1
                continue
            if not row["Title"].strip():
                missing_title += 1
                continue

            # Algorithm R: chỉ đếm các câu hỏi đủ điều kiện khi chọn vị trí.
            eligible += 1
            if eligible <= sample_size:
                sample.append(tuple(row[key] for key in FIELDS))
            else:
                slot = rng.randrange(eligible)
                if slot < sample_size:
                    sample[slot] = tuple(row[key] for key in FIELDS)

    if eligible < sample_size:
        raise ValueError(f"Chỉ có {eligible} câu hợp lệ, cần {sample_size}")

    Path(target).parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as out:
        out.write(HEADER + "\n")
        for record in sample:
            # TSV thuần, giữ nguyên dấu nháy trong HTML. Stage 2 tắt quote.
            out.write("\t".join(BREAKS.sub(" ", s).strip() for s in record) + "\n")

    return dict(total=total, closed=closed, missing_title=missing_title,
                eligible=eligible, sampled=len(sample), seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=LOCAL_RAW_QUESTIONS_CSV)
    parser.add_argument("--output", default=LOCAL_STAGED_QUESTIONS_TSV)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    stats = prepare_sample(args.input, args.output, args.sample_size, args.seed)
    print("Stage 0 EDA", json.dumps(stats))


if __name__ == "__main__":
    main()
