"""Run with:  pytest -q"""
import pytest
import core


@pytest.fixture(scope="module")
def data():
    df0 = core.prepare(core.make_demo_data())
    target, salary = core.guess_columns(df0)
    df = core.make_frame(df0, target, core.guess_positive(df0[target]), salary)
    feats, _ = core.candidate_features(df, [target, salary])
    num, cat = core.split_types(df, feats)
    return df, salary, num, cat


def test_detects_columns():
    target, salary = core.guess_columns(core.prepare(core.make_demo_data()))
    assert (target, salary) == ("status", "salary")


def test_id_column_is_dropped(data):
    df, salary, num, cat = data
    assert "sl_no" not in num + cat


def test_sql_matches_pandas(data):
    df, salary, num, cat = data
    con = core.to_sqlite(df)
    out, _ = core.run_sql(con, f"SELECT ROUND(100.0*AVG({core.TARGET}),1) AS r FROM {core.TABLE}")
    assert out["r"][0] == round(df[core.TARGET].mean() * 100, 1)


def test_sql_is_read_only(data):
    con = core.to_sqlite(data[0])
    with pytest.raises(ValueError):
        core.run_sql(con, "DROP TABLE students")


def test_model_beats_baseline_or_close(data):
    df, salary, num, cat = data
    r = core.train_classifier(core.model_frame(df, num, cat), df[core.TARGET], num, cat)
    assert r["results"]["test_accuracy"].max() >= r["baseline_accuracy"] - 0.05


def test_works_without_salary_and_derives_target():
    df0 = core.prepare(core.make_demo_data()).drop(columns=["status"])
    df = core.make_frame(df0, None, None, "salary")
    assert df[core.TARGET].sum() == df0["salary"].notna().sum()
