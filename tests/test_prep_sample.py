import csv
from importlib import import_module

import pytest

prepare_sample = import_module("src.prep.00_prepare_sample").prepare_sample


def write_csv(path, rows):
    with path.open("w", encoding="latin1", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Id", "CreationDate", "ClosedDate", "Score", "Title", "Body"])
        writer.writerows(rows)


def test_multiline_latin1_and_filters(tmp_path):
    source = tmp_path / "Questions.csv"
    target = tmp_path / "staged" / "sample.tsv"
    write_csv(source, [
        [1, "2009", "NA", -2, '"Café"\tSQL', "a\r\n\tb\nc"],
        [2, "2010", "2011", 1, "Closed", ""],
        [3, "2011", "", 0, " \t", "missing title"],
        [4, "2012", "", 2, "Open", ""],
    ])
    stats = prepare_sample(source, target, 2)
    assert stats == dict(total=4, closed=1, missing_title=1, eligible=2, sampled=2, seed=42)
    assert target.read_bytes().decode("utf-8") == (
        "id\tcreation_date\tscore\ttitle\tbody\n"
        '1\t2009\t-2\t"Café" SQL\ta b c\n'
        "4\t2012\t2\tOpen\t\n"
    )


def test_reservoir_reproducible(tmp_path):
    source, target = tmp_path / "input.csv", tmp_path / "sample.tsv"
    write_csv(source, [(i, "", "NA", 0, "Title", "body") for i in range(100)])

    def ids(seed):
        prepare_sample(source, target, 10, seed)
        return [int(row.split("\t")[0]) for row in target.read_text().splitlines()[1:]]

    sample = ids(42)
    assert len(set(sample)) == 10
    assert max(sample) >= 10
    assert sample == ids(42)
    assert sample != ids(43)


@pytest.mark.parametrize("size", [0, -1, 2])
def test_invalid_size_preserves_output(tmp_path, size):
    source, target = tmp_path / "input.csv", tmp_path / "sample.tsv"
    write_csv(source, [(1, "", "", 0, "Title", "body")])
    target.write_text("previous")
    with pytest.raises(ValueError):
        prepare_sample(source, target, size)
    assert target.read_text() == "previous"
