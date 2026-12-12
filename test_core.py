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


def test_column_dictionary_explains_abbreviations(data):
    df, *_ = data
    descriptions, engine = core.analyze_columns(df, use_llm=False)
    assert "Built-in" in engine
    assert descriptions["ssc_p"]["label"] == "10th Grade (%)"
    assert core.friendly_pair("ssc_p", descriptions) == "10th Grade (%) (ssc_p)"
    assert "12th Grade Board" in core.friendly_name("hsb")
    dict_df = core.column_dictionary(df, descriptions=descriptions)
    assert {"Understandable Name", "Original Column", "What It Represents"}.issubset(dict_df.columns)
    assert "ssc_p" in dict_df["Original Column"].values


def test_local_llm_interpreter_uses_ollama_when_available(data, monkeypatch):
    df, *_ = data
    monkeypatch.setattr(core, "detect_ollama_models", lambda *a, **kw: ["llama3.2"])
    monkeypatch.setattr(
        core,
        "ask_ollama_json",
        lambda *a, **kw: {"ssc_p": {"label": "Class 10 Percentage", "meaning": "10th board marks"}},
    )
    descriptions, engine = core.analyze_columns(df, cols=["ssc_p"], use_llm=True)
    assert "Local LLM" in engine
    assert descriptions["ssc_p"]["label"] == "Class 10 Percentage"
    assert descriptions["ssc_p"]["meaning"] == "10th board marks"


def test_sql_reports_from_sql_folder(data):
    df, salary, num, cat = data
    con = core.to_sqlite(df)
    reports = core.available_reports(df, num, cat, salary)
    assert len(reports) >= 5
    for rep in reports:
        out, ms, sql_text, takeaway = core.run_report(con, rep)
        assert sql_text.strip()
        assert isinstance(takeaway, str) and len(takeaway) > 10
        assert out is not None


def test_stakeholder_translations(data):
    df, salary, num, cat = data
    con = core.to_sqlite(df)
    ft = core.factor_table(df, num, cat, salary)
    assert "display_name" in ft.columns
    assert "placement_meaning" in ft.columns
    msg = core.explain_factor_insight(con, ft.iloc[0]["factor"], ft.iloc[0]["type"],
                                      ft.iloc[0]["placement_strength"], salary)
    assert "%" in msg
    clf = core.train_classifier(core.model_frame(df, num, cat), df[core.TARGET], num, cat)
    plain = core.explain_classifier_for_stakeholders(clf)
    assert all(k in plain for k in ("headline", "confusion_plain", "ranking_plain", "drivers_plain"))
