from importlib import import_module

import pytest
from pyspark.sql import SparkSession

job = import_module("src.spark_jobs.02_spark_preprocess")


@pytest.fixture(scope="module")
def spark():
    session = (SparkSession.builder.master("local[2]").appName("TestPreprocess")
               .config("spark.ui.enabled", "false").getOrCreate())
    yield session
    session.stop()


def test_normalize_and_remove_noise(spark):
    frame = spark.createDataFrame([(
        "7", "C++ C# F#",
        '<pre><code>ignore</code></pre> <code class="x">hidden</code> '
        '<p>ASP.NET .NET Node.js React.js Vue.js Objective-C</p> '
        'https://example.org/path &amp; &lt; &gt; &quot; &#39; '
        'the please problem using 123 z python3 ' + 'x' * 31,
    )], ["id", "title", "body"])
    row = job.preprocess(frame).first()
    assert row.tokens == ["cpp", "csharp", "fsharp"] * 2 + [
        "aspnet", "dotnet", "nodejs", "reactjs", "vuejs", "objectivec", "python3"
    ]
    assert row.token_count == len(row.tokens)
    assert 'ignore' not in row.clean_text and 'https' not in row.clean_text
    assert '&' in row.clean_text and '&amp;' not in row.clean_text


def test_body_limit_and_threshold(spark):
    frame = spark.createDataFrame([
        ("1", "Spark", "  " + "sql  " * 150 + "overflow"),
        ("2", "Spark", "query"),
        ("3", "Spark", None),
        ("bad", "Python Spark", ""),
        ("4", None, "python spark java"),
    ], ["id", "title", "body"])
    rows = {r.id: r for r in job.preprocess(frame).collect()}
    assert set(rows) == {1, 2}
    assert rows[1].tokens == ["spark", "spark"] + ["sql"] * 150
    assert rows[2].token_count == 3
    assert job.preprocess(frame, 4).count() == 1
    with pytest.raises(ValueError):
        job.preprocess(frame, 2)


def test_tsv_to_parquet(spark, tmp_path):
    source = tmp_path / "input.tsv"
    target = (tmp_path / "output.parquet").as_uri()
    source.write_text(
        "id\tcreation_date\tscore\ttitle\tbody\n"
        '3000000000\t2009\t0\t"Spark"\tSQL\n'
        "2\t2009\t1\tHelp\t\n", encoding="utf-8"
    )
    stats = job.run(spark, source.as_uri(), target)
    assert stats["input"] == 2 and stats["kept"] == stats["removed"] == 1
    output = spark.read.parquet(target)
    assert output.dtypes == [
        ("id", "bigint"), ("title", "string"), ("clean_text", "string"),
        ("tokens", "array<string>"), ("token_count", "int"),
    ]
    row = output.first()
    assert row.id == 3000000000 and row.title == '"Spark"'
    assert row.tokens == ["spark", "spark", "sql"]
