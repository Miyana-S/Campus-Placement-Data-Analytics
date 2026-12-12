"""
core.py - all the logic for the project (no UI code here).

Pipeline:  raw table -> clean -> SQLite (sql/ scripts) -> local LLM / semantic profiler -> factor ranking -> ML models

Everything is driven by the columns that exist in the data, so the same code
works for the Kaggle Campus Recruitment dataset and for any similar file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TABLE = "students"  # name of the SQL table
TARGET = "is_placed"  # 0/1 column we create from the user's placement column
SQL_DIR = Path(__file__).parent / "sql"
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MAX_CATEGORIES = 30  # categorical columns with more values than this are dropped
POSITIVE_WORDS = {"placed", "yes", "y", "true", "1", "1.0", "selected", "hired",
                  "offered", "employed", "success"}

# General linguistic token rules used as fallback when no local LLM runtime is active
_TOKEN_EXPANSIONS: dict[str, str] = {
    "sl": "Serial",
    "sno": "Serial Number",
    "rollno": "Roll Number",
    "ssc": "10th Grade",
    "hsc": "12th Grade",
    "hsb": "12th Grade Board",
    "ssb": "10th Grade Board",
    "ug": "Undergrad",
    "pg": "Postgrad",
    "deg": "Undergrad Degree",
    "degree": "Undergrad Degree",
    "etest": "Employability Test",
    "workex": "Prior Work Experience",
    "exp": "Experience",
    "specialisation": "MBA Specialisation",
    "specialization": "Specialisation",
    "mba": "MBA",
    "cgpa": "College CGPA",
    "gpa": "GPA",
    "ctc": "Annual Salary (CTC)",
    "lpa": "Annual Salary (LPA)",
    "salary": "Annual Salary Package",
    "pkg": "Salary Package",
    "status": "Placement Outcome",
    "is": "",
    "placed": "Placed Indicator",
    "dept": "Department",
    "proj": "Projects",
    "cert": "Certifications",
    "comm": "Communication",
    "tech": "Technical",
    "apt": "Aptitude",
    "no": "Number",
    "id": "ID",
    "pct": "(%)",
    "perc": "(%)",
    "p": "(%)",
    "b": "Board",
    "s": "Stream",
    "t": "Major / Type",
}

_VALUE_EXPANSIONS: dict[str, str] = {
    "M": "Male (M)",
    "F": "Female (F)",
    "Comm&Mgmt": "Commerce & Management (Comm&Mgmt)",
    "Sci&Tech": "Science & Technology (Sci&Tech)",
    "Mkt&Fin": "Marketing & Finance (Mkt&Fin)",
    "Mkt&HR": "Marketing & HR (Mkt&HR)",
}

TECHNICAL_GLOSSARY: list[tuple[str, str, str]] = [
    ("Placement Strength (0 to 1)",
     "Correlation / Cramér's V",
     "Measures how closely a factor moves with getting placed. Near 0 means little difference; above 0.30 is a noticeable difference; above 0.50 is a major differentiator."),
    ("Salary Strength (0 to 1)",
     "Spearman / Correlation Ratio",
     "Among placed students, measures how strongly a factor relates to higher or lower salary packages."),
    ("Quartiles (Q1–Q4)",
     "SQL NTILE(4) Window Function",
     "Splits students evenly into four score brackets from lowest 25% (Q1) to highest 25% (Q4) so you can compare placement rates across score tiers."),
    ("Cross-Validated & Test Accuracy",
     "5-fold CV / 80–20 Split",
     "Percentage of students whose placement outcome the model predicted correctly on unseen data."),
    ("ROC-AUC",
     "Area Under ROC Curve",
     "Probability (0 to 1) that the model scores a randomly chosen placed student higher than a randomly chosen unplaced student (0.50 = coin flip, 0.85+ = strong)."),
    ("R² & Mean Abs. Error",
     "Regression Metrics (Log Scale)",
     "MAE is the typical gap between predicted and actual salary. R² shows how much of pay variation the student profile explains."),
]


# --------------------------------------------------------------------------- #
# 0. Local LLM & Data-Driven Semantic Profiler
# --------------------------------------------------------------------------- #
def detect_ollama_models(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 0.8) -> list[str]:
    """Return locally available Ollama model names, preferring generation models first."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        names = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        # Put embedding-only models at the end so default picks a text-generation model
        return sorted(names, key=lambda n: ("embed" in n.lower() or "bge" in n.lower() or "minilm" in n.lower()))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return []


def _extract_json_object(text: str) -> dict | list | None:
    """Parse JSON cleanly even if wrapped in markdown code fences or extra text."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except ValueError:
        m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except ValueError:
                return None
    return None


def _ask_ollama_json_detail(prompt: str, model: str, base_url: str = DEFAULT_OLLAMA_URL,
                            timeout: float = 60.0) -> tuple[dict | list | None, str | None]:
    """Query a local Ollama LLM and return (parsed_json, error_message)."""
    url = base_url.rstrip("/") + "/api/generate"
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 900},
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            outer = json.loads(resp.read().decode("utf-8"))
        if outer.get("error"):
            return None, str(outer["error"])
        text = outer.get("response", "").strip()
        if not text:
            return None, "empty response from model"
        parsed = _extract_json_object(text)
        if parsed is None:
            return None, "response was not valid JSON"
        return parsed, None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return None, str(e)


_LAST_OLLAMA_ERROR: str | None = None


def ask_ollama_json(prompt: str, model: str, base_url: str = DEFAULT_OLLAMA_URL,
                    timeout: float = 60.0) -> dict | list | None:
    """Query a local Ollama LLM requesting structured JSON output."""
    global _LAST_OLLAMA_ERROR
    parsed, err = _ask_ollama_json_detail(prompt, model=model, base_url=base_url, timeout=timeout)
    _LAST_OLLAMA_ERROR = err
    return parsed


def _summarize_series(series: pd.Series | None) -> str:
    if series is None:
        return ""
    non_null = series.dropna()
    if not len(non_null):
        return "all missing"
    if pd.api.types.is_numeric_dtype(non_null) and non_null.nunique() > 6:
        return f"{non_null.min():.1f} to {non_null.max():.1f} (avg {non_null.mean():.1f})"
    vals = [str(v) for v in non_null.unique()[:4]]
    suffix = "..." if non_null.nunique() > 4 else ""
    return ", ".join(vals) + suffix


def _infer_column_from_data(col: str, series: pd.Series | None = None) -> dict[str, str]:
    """Dynamically infer column meaning from token morphology + observed data values."""
    parts = [p for p in re.split(r"[_\s]+", col.lower().strip()) if p]
    expanded = []
    for p in parts:
        tok = _TOKEN_EXPANSIONS.get(p, p.capitalize())
        if tok:
            expanded.append(tok)
    friendly = " ".join(expanded)
    friendly = re.sub(r"\s+\(%\)$", " (%)", friendly).strip() or col

    samples = _summarize_series(series)
    meaning_bits = []
    if series is not None and len(series.dropna()):
        non_null = series.dropna()
        if pd.api.types.is_numeric_dtype(non_null):
            lo, hi = float(non_null.min()), float(non_null.max())
            if non_null.nunique() <= 2 and set(non_null.unique()).issubset({0, 1}):
                meaning_bits.append("Binary flag (0 or 1)")
            elif 0 <= lo and hi <= 100 and ("(%)" in friendly or "score" in col.lower() or parts[-1] == "p"):
                if "(%)" not in friendly:
                    friendly = f"{friendly} (%)"
                meaning_bits.append(f"Percentage score ranging from {lo:.1f}% to {hi:.1f}%")
            elif hi >= 10000 and any(k in col.lower() for k in ("sal", "ctc", "pkg", "pay", "comp")):
                meaning_bits.append(f"Compensation figure ranging from {lo:,.0f} to {hi:,.0f}")
            else:
                meaning_bits.append(f"Numeric measurement ({lo:.1f} to {hi:.1f})")
        else:
            cats = [str(v) for v in non_null.unique()[:5]]
            meaning_bits.append(f"Categorical group with values such as {', '.join(cats)}")
    else:
        meaning_bits.append(f"Column '{col}' in the student dataset")

    pair = f"{friendly} ({col})" if friendly.lower() != col.lower() else friendly
    return {
        "column": col,
        "label": friendly,
        "pair": pair,
        "meaning": "; ".join(meaning_bits),
        "samples": samples,
    }


def analyze_columns(df: pd.DataFrame, cols: list[str] | None = None,
                    use_llm: bool = True, llm_url: str = DEFAULT_OLLAMA_URL,
                    llm_model: str | None = None) -> tuple[dict[str, dict[str, str]], str]:
    """
    Interpret column abbreviations and technical terms.
    Uses a local LLM (Ollama) when running; otherwise falls back to the
    built-in data-driven semantic profiler.
    """
    target_cols = cols if cols is not None else [c for c in df.columns if c != TARGET]
    descriptions = {c: _infer_column_from_data(c, df[c] if c in df.columns else None) for c in target_cols}
    engine = "Built-in Data Profiler"

    if not use_llm or not target_cols:
        return descriptions, engine

    models = detect_ollama_models(llm_url)
    chosen_model = llm_model if (llm_model and llm_model in models) else (models[0] if models else None)
    if not chosen_model:
        return descriptions, engine

    schema_snapshot = []
    for c in target_cols:
        s = df[c] if c in df.columns else None
        dtype = str(s.dtype) if s is not None else "unknown"
        schema_snapshot.append({
            "column": c,
            "dtype": dtype,
            "sample_values": _summarize_series(s),
        })

    prompt = (
        "You are a data analyst explaining tabular column abbreviations to non-technical stakeholders.\n"
        "Return ONLY a JSON object whose top-level keys are the exact column names listed below. "
        'Each value must be {"label": "<short plain-English title>", "meaning": "<1-sentence stakeholder explanation>"}.\n'
        f"Columns:\n{json.dumps(schema_snapshot, indent=2)}"
    )
    parsed = ask_ollama_json(prompt, model=chosen_model, base_url=llm_url)
    err = _LAST_OLLAMA_ERROR if parsed is None else None

    # Normalize common LLM JSON wrappers ({columns: {...}} or [{column: ..., label: ...}])
    mapping: dict[str, dict] = {}
    if isinstance(parsed, dict):
        for wrapper_key in ("columns", "results", "schema", "fields"):
            if wrapper_key in parsed and isinstance(parsed[wrapper_key], (dict, list)) and len(parsed) == 1:
                parsed = parsed[wrapper_key]
                break
    if isinstance(parsed, dict):
        mapping = {str(k).lower(): v for k, v in parsed.items() if isinstance(v, dict)}
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and item.get("column"):
                mapping[str(item["column"]).lower()] = item

    updated = 0
    for c in target_cols:
        item = mapping.get(c.lower())
        if isinstance(item, dict) and (item.get("label") or item.get("name") or item.get("title")):
            lbl = str(item.get("label") or item.get("name") or item.get("title")).strip()
            meaning = str(item.get("meaning") or item.get("description") or descriptions[c]["meaning"]).strip()
            descriptions[c]["label"] = lbl
            descriptions[c]["pair"] = f"{lbl} ({c})" if lbl.lower() != c.lower() else lbl
            descriptions[c]["meaning"] = meaning
            updated += 1
    if updated:
        engine = f"Local LLM (Ollama · {chosen_model})"
    else:
        reason = err or "unexpected JSON format"
        engine = f"Built-in Data Profiler (Ollama {chosen_model} fallback: {reason})"
    return descriptions, engine


def describe_column(col: str, series: pd.Series | None = None,
                    descriptions: dict[str, dict[str, str]] | None = None) -> dict[str, str]:
    """Return plain-English label, mapping pair, meaning, and sample summary for a column."""
    if descriptions and col in descriptions:
        return descriptions[col]
    return _infer_column_from_data(col, series)


def friendly_name(col: str, descriptions: dict[str, dict[str, str]] | None = None) -> str:
    return describe_column(col, descriptions=descriptions)["label"]


def friendly_pair(col: str, descriptions: dict[str, dict[str, str]] | None = None) -> str:
    return describe_column(col, descriptions=descriptions)["pair"]


def format_value(col: str, val) -> str:
    """Expand common shorthand category values cleanly while preserving original code."""
    s = str(val)
    if s in _VALUE_EXPANSIONS:
        return _VALUE_EXPANSIONS[s]
    if col.lower() in {"ssc_b", "hsc_b", "hsb"}:
        if s == "Central":
            return "Central Board (Central)"
        if s == "Others":
            return "State / Other Board (Others)"
    if col.lower() == "workex":
        if s == "Yes":
            return "Has Work Experience (Yes)"
        if s == "No":
            return "No Work Experience (No)"
    return s


def column_dictionary(df: pd.DataFrame, cols: list[str] | None = None,
                      descriptions: dict[str, dict[str, str]] | None = None) -> pd.DataFrame:
    """Build a 'Which is Which' table mapping technical column names to plain-English meanings."""
    target_cols = cols if cols is not None else [c for c in df.columns if c != TARGET]
    rows = []
    for c in target_cols:
        info = describe_column(c, df[c] if c in df.columns else None, descriptions=descriptions)
        rows.append({
            "Understandable Name": info["label"],
            "Original Column": info["column"],
            "What It Represents": info["meaning"],
            "Values in Your Data": info["samples"],
        })
    return pd.DataFrame(rows)


def strength_band(score: float) -> str:
    """Convert a 0..1 statistical strength score into a plain-English tier."""
    if pd.isna(score):
        return "Not enough data"
    if score >= 0.50:
        return "Strong driver"
    if score >= 0.30:
        return "Moderate driver"
    if score >= 0.15:
        return "Mild link"
    return "Weak / minor link"


def explain_factor_insight(con: sqlite3.Connection, col: str, kind: str,
                           placement_strength: float, salary: str | None,
                           descriptions: dict[str, dict[str, str]] | None = None) -> str:
    """Translate a factor's statistical strength into a concrete stakeholder sentence."""
    band = strength_band(placement_strength)
    name = friendly_pair(col, descriptions)
    g, _ = group_summary(con, col, kind, salary)
    if len(g) < 2:
        return f"{name} has a {band.lower()} with placement."
    ordered = g.sort_values("placement_rate")
    lo, hi = ordered.iloc[0], ordered.iloc[-1]
    gap = hi["placement_rate"] - lo["placement_rate"]
    hi_grp = format_value(col, hi["grp"]) if kind == "categorical" else hi["grp"]
    lo_grp = format_value(col, lo["grp"]) if kind == "categorical" else lo["grp"]
    msg = (f"**{name}** is a **{band.lower()}** ({placement_strength:.2f}/1.00): "
           f"*{hi_grp}* reached a **{hi['placement_rate']:.0f}%** placement rate versus "
           f"**{lo['placement_rate']:.0f}%** for *{lo_grp}* ({gap:+.0f} percentage-point gap).")
    if salary and "avg_salary" in g and g["avg_salary"].notna().sum() >= 2:
        s_ord = g.dropna(subset=["avg_salary"]).sort_values("avg_salary")
        s_lo, s_hi = s_ord.iloc[0], s_ord.iloc[-1]
        s_hi_grp = format_value(col, s_hi["grp"]) if kind == "categorical" else s_hi["grp"]
        msg += f" Highest average pay was in *{s_hi_grp}* ({s_hi['avg_salary']:,.0f})."
    return msg


def explain_classifier_for_stakeholders(clf: dict,
                                      descriptions: dict[str, dict[str, str]] | None = None) -> dict[str, str]:
    """Turn ML metrics (accuracy, ROC-AUC, confusion matrix) into plain-English stakeholder takeaways."""
    res = clf["results"]
    best_row = res[res["model"] == clf["best"]].iloc[0]
    acc = best_row["test_accuracy"] * 100
    base = clf["baseline_accuracy"] * 100
    auc = best_row["test_roc_auc"]
    lift = acc - base

    cm = clf["confusion"]
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])
    total_test = tn + fp + fn + tp

    top_factors = [friendly_pair(f, descriptions) for f in clf["importance"].head(3)["factor"].tolist()]

    if lift >= 10:
        lift_text = f"That is **+{lift:.1f} percentage points better** than simply guessing the most common outcome ({base:.1f}%)."
    elif lift > 0:
        lift_text = f"That beats always guessing the majority ({base:.1f}%) by **+{lift:.1f} percentage points**."
    else:
        lift_text = f"Performance is close to always guessing the majority ({base:.1f}%), meaning unmeasured factors (like interviews) also play a role."

    return {
        "headline": (
            f"The **{clf['best']}** model correctly predicts **{acc:.1f}%** of unseen students "
            f"({tp + tn} out of {total_test}). {lift_text}"
        ),
        "confusion_plain": (
            f"Out of {total_test} test students: correctly identified **{tp}** placed and **{tn}** not-placed students; "
            f"missed **{fn}** placed students and gave **{fp}** false alarms."
        ),
        "ranking_plain": (
            f"Ranking ability (ROC-AUC **{auc:.2f}**): if you pick one placed and one unplaced student at random, "
            f"the model scores the placed student higher **{auc * 100:.0f}%** of the time."
        ),
        "drivers_plain": f"The model relies most heavily on: **{', '.join(top_factors)}**.",
    }


def explain_salary_for_stakeholders(sal_model: dict) -> str:
    """Translate salary R² and MAE into a practical stakeholder summary."""
    best = sal_model["results"].set_index("model").loc[sal_model["best"]]
    mae, r2, base_mae = float(best["mae"]), float(best["r2"]), float(sal_model["baseline_mae"])
    if r2 >= 0.35:
        fit_note = "Academic and profile details explain a meaningful share of pay differences."
    elif r2 >= 0.10:
        fit_note = "Academic scores explain a modest part of salary differences, while company tier and interview rounds likely drive the rest."
    else:
        fit_note = "Student background columns alone explain very little of salary variation (employer role and negotiation likely dominate once placed)."
    return (
        f"On average, the **{sal_model['best']}** salary estimate is within **±{mae:,.0f}** of actual pay "
        f"(compared to ±{base_mae:,.0f} if you guessed the typical median salary for everyone). {fit_note}"
    )


def explain_student_prediction(entry: dict, df: pd.DataFrame, numeric: list[str],
                               categorical: list[str], prob: float,
                               descriptions: dict[str, dict[str, str]] | None = None) -> list[str]:
    """Give practical profile insights explaining why a student received this prediction."""
    placed = df[df[TARGET] == 1]
    not_placed = df[df[TARGET] == 0]
    notes = []

    diffs = []
    for c in numeric:
        if c not in entry or pd.isna(entry[c]):
            continue
        p_mean = placed[c].mean()
        np_mean = not_placed[c].mean()
        std = df[c].std()
        std = 1.0 if pd.isna(std) or std == 0 else float(std)
        if pd.notna(p_mean) and pd.notna(np_mean):
            z_vs_placed = (float(entry[c]) - float(p_mean)) / std
            favors_placed = p_mean >= np_mean
            helpful = z_vs_placed >= -0.15 if favors_placed else z_vs_placed <= 0.15
            diffs.append((abs(z_vs_placed), c, float(entry[c]), float(p_mean), helpful))
    diffs.sort(reverse=True)
    for _, c, val, p_mean, helpful in diffs[:3]:
        tag = "Strength" if helpful else "Watch area"
        cmp_word = "at or above" if val >= p_mean else "below"
        notes.append(f"**{tag} — {friendly_pair(c, descriptions)}:** Entered **{val:.1f}**, which is {cmp_word} the placed-student average ({p_mean:.1f}).")

    for c in categorical:
        if c not in entry:
            continue
        sub = df[df[c].astype(str) == str(entry[c])]
        if len(sub) >= 5:
            rate = sub[TARGET].mean() * 100
            overall = df[TARGET].mean() * 100
            if abs(rate - overall) >= 7:
                notes.append(
                    f"**Category context — {friendly_pair(c, descriptions)}:** Students in *{format_value(c, entry[c])}* "
                    f"were placed **{rate:.0f}%** of the time (overall average: {overall:.0f}%)."
                )
                break

    if not notes:
        notes.append("This profile sits close to the overall dataset median across key metrics.")
    return notes


# --------------------------------------------------------------------------- #
# 1. Loading and cleaning
# --------------------------------------------------------------------------- #
def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """snake_case column names, trim text, turn numeric-looking text into numbers."""
    df = raw.copy()
    names, seen = [], {}
    for c in df.columns:
        n = re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip()).strip("_").lower() or "col"
        if n[0].isdigit():
            n = "c_" + n
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    df.columns = names

    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            s = df[c].astype("object").map(lambda v: v.strip() if isinstance(v, str) else v)
            s = s.replace("", np.nan)
            as_num = pd.to_numeric(s, errors="coerce")
            if s.notna().sum() and as_num.notna().sum() >= 0.9 * s.notna().sum():
                df[c] = as_num
            else:
                df[c] = s
    return df.dropna(how="all").reset_index(drop=True)


def guess_columns(df: pd.DataFrame):
    """Best guess of (placement-status column, salary column) from column names."""
    def find(keys, ok):
        for k in keys:
            for c in df.columns:
                if k in c and ok(c):
                    return c
        return None

    salary = find(["salary", "ctc", "package", "lpa", "compensation"],
                  lambda c: pd.api.types.is_numeric_dtype(df[c]))
    target = find(["placement_status", "placed", "status", "placement", "hired", "selected", "offer"],
                  lambda c: c != salary and 2 <= df[c].nunique(dropna=True) <= 10)
    return target, salary


def guess_positive(series: pd.Series):
    """Which value of the status column means 'placed'?"""
    vals = list(series.dropna().unique())
    for v in vals:
        if str(v).strip().lower() in POSITIVE_WORDS:
            return v
    return vals[0] if vals else None


def make_frame(df: pd.DataFrame, target: str | None, positive, salary: str | None) -> pd.DataFrame:
    """Add the 0/1 `is_placed` column. If `target` is None, 'has a salary' means placed."""
    out = df.copy()
    if salary:
        out[salary] = pd.to_numeric(out[salary], errors="coerce")
        out.loc[out[salary] <= 0, salary] = np.nan
    if target is None:
        if not salary:
            raise ValueError("Pick a placement-status column or a salary column.")
        out[TARGET] = out[salary].notna().astype(int)
    else:
        out = out[out[target].notna()].copy()
        out[TARGET] = (out[target].astype(str) == str(positive)).astype(int)
    return out.reset_index(drop=True)


def candidate_features(df: pd.DataFrame, exclude=()):
    """Return (usable feature columns, {dropped column: reason})."""
    keep, dropped = [], {}
    n = len(df)
    for c in df.columns:
        if c in exclude or c == TARGET:
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        if re.search(r"(^|_)(id|sl_no|slno|sno|serial|roll|rollno|name|index)($|_)", c):
            dropped[c] = "looks like an ID / name"
        elif nun <= 1:
            dropped[c] = "constant column"
        elif s.isna().mean() > 0.6:
            dropped[c] = "more than 60% missing"
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_float_dtype(s) and nun == n and n > 20:
            dropped[c] = "unique per row (ID)"
        elif not pd.api.types.is_numeric_dtype(s) and nun > MAX_CATEGORIES:
            dropped[c] = f"too many distinct values ({nun})"
        else:
            keep.append(c)
    return keep, dropped


def split_types(df: pd.DataFrame, features):
    """Numeric = real numbers with more than 6 distinct values. Everything else is categorical."""
    num, cat = [], []
    for c in features:
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 6:
            num.append(c)
        else:
            cat.append(c)
    return num, cat


# --------------------------------------------------------------------------- #
# 2. SQL layer (SQLite DBMS backed by sql/ scripts)
# --------------------------------------------------------------------------- #
def q(col: str) -> str:
    """Quote a column name for SQL."""
    return '"' + col.replace('"', '""') + '"'


def load_sql_file(rel_path: str) -> str:
    """Read a SQL script from the project's sql/ directory."""
    path = SQL_DIR / rel_path
    return path.read_text(encoding="utf-8")


def _strip_sql_comments(sql: str) -> str:
    lines = [ln for ln in sql.splitlines() if not ln.lstrip().startswith("--")]
    return "\n".join(lines).strip()


def to_sqlite(df: pd.DataFrame) -> sqlite3.Connection:
    """Load dataset into an in-memory SQLite DBMS and initialize reusable analytical views."""
    con = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql(TABLE, con, index=False)
    con.execute(f"CREATE VIEW IF NOT EXISTS v_placed_students AS SELECT * FROM {TABLE} WHERE {TARGET} = 1")
    return con


def run_sql(con: sqlite3.Connection, sql: str):
    """Run one read-only SELECT. Returns (DataFrame, milliseconds)."""
    cleaned = _strip_sql_comments(sql).rstrip(";").strip()
    if not re.match(r"^(select|with)\b", cleaned, re.I) or ";" in cleaned:
        raise ValueError("Only a single SELECT query is allowed.")
    con.execute("PRAGMA query_only = ON")
    t0 = time.perf_counter()
    out = pd.read_sql_query(cleaned, con)
    return out, (time.perf_counter() - t0) * 1000


def group_sql(col: str, kind: str, salary: str | None) -> str:
    """SQL loaded from sql/templates/ showing placement rate (and avg salary) per group."""
    if kind == "numeric":
        tmpl = load_sql_file("templates/group_numeric_quartiles.sql")
        sal_in = f", {q(salary)} AS sal" if salary else ""
        sal_out = ",\n       ROUND(AVG(sal), 0) AS avg_salary" if salary else ""
        return tmpl.format(table=TABLE, target=TARGET, col=q(col), sal_in=sal_in, sal_out=sal_out).strip().rstrip(";")
    tmpl = load_sql_file("templates/group_categorical.sql")
    sal_out = f",\n       ROUND(AVG({q(salary)}), 0) AS avg_salary" if salary else ""
    return tmpl.format(table=TABLE, target=TARGET, col=q(col), sal_out=sal_out).strip().rstrip(";")


def group_summary(con, col, kind, salary):
    sql = group_sql(col, kind, salary)
    out, _ = run_sql(con, sql)
    return out, sql


def available_reports(df: pd.DataFrame, numeric: list[str], categorical: list[str],
                      salary: str | None,
                      descriptions: dict[str, dict[str, str]] | None = None) -> list[dict[str, str]]:
    """Build stakeholder-friendly report options powered in the background by sql/ scripts."""
    cols = set(df.columns)
    has_kaggle = {"ssc_p", "hsc_p", "hsc_s", "degree_p", "degree_t", "workex", "specialisation", "mba_p", "salary"}.issubset(cols)
    reports = []

    if has_kaggle and salary == "salary":
        reports.extend([
            {
                "id": "overall_summary",
                "title": "Cohort Overview & Salary Bounds",
                "question": "How many students were placed overall, and what are the low/average/top salary offers?",
                "sql_file": "sql/queries/01_overall_summary.sql",
                "sql": load_sql_file("queries/01_overall_summary.sql"),
            },
            {
                "id": "workex_impact",
                "title": "Impact of Prior Work Experience",
                "question": "Do students with prior internships or work experience get placed more often or earn more?",
                "sql_file": "sql/queries/02_work_experience_impact.sql",
                "sql": load_sql_file("queries/02_work_experience_impact.sql"),
            },
            {
                "id": "academic_quartiles",
                "title": "10th Grade Score Tiers (Bottom 25% vs Top 25%)",
                "question": "How sharply does placement rate rise from the lowest to highest 10th-grade score quarter?",
                "sql_file": "sql/queries/03_academic_quartiles.sql",
                "sql": load_sql_file("queries/03_academic_quartiles.sql"),
            },
            {
                "id": "stream_specialisation",
                "title": "Academic Stream, Major & MBA Track Comparison",
                "question": "Which combinations of 12th stream, undergrad degree, and MBA track perform best?",
                "sql_file": "sql/queries/04_stream_specialisation_breakdown.sql",
                "sql": load_sql_file("queries/04_stream_specialisation_breakdown.sql"),
            },
            {
                "id": "top_salaries",
                "title": "Top 10 Salary Packages & Student Profiles",
                "question": "What do the highest-compensated graduates have in common?",
                "sql_file": "sql/queries/05_top_compensation_profiles.sql",
                "sql": load_sql_file("queries/05_top_compensation_profiles.sql"),
            },
            {
                "id": "high_potential_unplaced",
                "title": "High-Scoring Students Who Missed Placement",
                "question": "Are there strong academic performers who remained unplaced and may need interview/career support?",
                "sql_file": "sql/queries/06_strong_candidates_unplaced.sql",
                "sql": load_sql_file("queries/06_strong_candidates_unplaced.sql"),
            },
        ])
    else:
        sal_sel = (f",\n    ROUND(AVG(CASE WHEN {TARGET}=1 THEN {q(salary)} END), 0) AS average_salary,"
                   f"\n    ROUND(MAX(CASE WHEN {TARGET}=1 THEN {q(salary)} END), 0) AS highest_salary") if salary else ""
        reports.append({
            "id": "overall_summary",
            "title": "Cohort Overview & Placement Rate",
            "question": "How many students were placed overall, and what are the summary numbers?",
            "sql_file": "dynamic (SQLite query)",
            "sql": f"SELECT COUNT(*) AS total_students,\n    SUM({TARGET}) AS placed_students,\n    ROUND(100.0 * AVG({TARGET}), 1) AS placement_rate_pct{sal_sel}\nFROM {TABLE};",
        })
        if categorical:
            c0 = categorical[0]
            reports.append({
                "id": "cat_breakdown",
                "title": f"Breakdown by {friendly_name(c0, descriptions)}",
                "question": f"How do placement rates compare across groups of {friendly_pair(c0, descriptions)}?",
                "sql_file": "sql/templates/group_categorical.sql",
                "sql": group_sql(c0, "categorical", salary),
            })
        if numeric:
            n0 = numeric[0]
            reports.append({
                "id": "num_quartiles",
                "title": f"Score Quarters for {friendly_name(n0, descriptions)}",
                "question": f"How does placement change from bottom 25% to top 25% of {friendly_pair(n0, descriptions)}?",
                "sql_file": "sql/templates/group_numeric_quartiles.sql",
                "sql": group_sql(n0, "numeric", salary),
            })
        if salary:
            reports.append({
                "id": "top_salaries",
                "title": "Top 10 Salary Offers",
                "question": "Which student profiles received the highest compensation packages?",
                "sql_file": "dynamic (SQLite query)",
                "sql": f"SELECT *\nFROM {TABLE}\nWHERE {TARGET} = 1 AND {q(salary)} IS NOT NULL\nORDER BY {q(salary)} DESC\nLIMIT 10;",
            })
    return reports


def run_report(con: sqlite3.Connection, report: dict[str, str]):
    """Execute a pre-defined report query silently in SQLite and generate a stakeholder summary."""
    out, ms = run_sql(con, report["sql"])
    rid = report["id"]
    if out.empty:
        takeaway = "No rows matched this report filter in the current dataset."
    elif rid == "overall_summary" and "placement_rate_pct" in out.columns:
        r = out.iloc[0]
        takeaway = (f"Out of **{int(r['total_students']):,}** students, **{int(r['placed_students']):,}** were placed "
                    f"(**{r['placement_rate_pct']}%** placement rate).")
        if "average_salary" in out.columns and pd.notna(r["average_salary"]):
            takeaway += f" Average salary among placed students is **{r['average_salary']:,.0f}** (up to **{r['highest_salary']:,.0f}**)."
    elif "placement_rate_pct" in out.columns and len(out) >= 2:
        hi = out.sort_values("placement_rate_pct").iloc[-1]
        lo = out.sort_values("placement_rate_pct").iloc[0]
        label_col = out.columns[0]
        takeaway = (f"Highest placement rate is **{hi['placement_rate_pct']}%** for *{hi[label_col]}*, "
                    f"compared to **{lo['placement_rate_pct']}%** for *{lo[label_col]}*.")
    elif rid == "high_potential_unplaced":
        takeaway = (f"Found **{len(out)}** unplaced student(s) whose 10th-grade and undergraduate marks beat the placed-student average — "
                    f"prime candidates for targeted interview coaching.")
    elif rid == "top_salaries":
        top_sal = out.iloc[0].get("salary_offer", None)
        takeaway = (f"Showing the top **{len(out)}** salary offers"
                    + (f", peaking at **{top_sal:,.0f}**." if pd.notna(top_sal) else "."))
    else:
        takeaway = f"Returned **{len(out):,}** summary row(s) directly from the SQLite database."
    return out, ms, report["sql"], takeaway


# --------------------------------------------------------------------------- #
# 3. Which factors matter? (simple statistics, 0 = no link, 1 = perfect link)
# --------------------------------------------------------------------------- #
def cramers_v(x, y) -> float:
    t = pd.crosstab(x, y)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))


def correlation_ratio(cat, num) -> float:
    d = pd.DataFrame({"c": cat, "v": num}).dropna()
    if d["c"].nunique() < 2 or len(d) < 3:
        return 0.0
    mean = d["v"].mean()
    ss_total = ((d["v"] - mean) ** 2).sum()
    if ss_total == 0:
        return 0.0
    ss_between = sum(len(g) * (g["v"].mean() - mean) ** 2 for _, g in d.groupby("c"))
    return float(np.sqrt(ss_between / ss_total))


def factor_table(df, numeric, categorical, salary,
                 descriptions: dict[str, dict[str, str]] | None = None):
    """Strength of each factor's link with placement and (among placed) with salary."""
    placed = df[df[TARGET] == 1]
    rows = []
    for c in numeric + categorical:
        is_num = c in numeric
        if is_num:
            d = df[[c, TARGET]].dropna()
            p = abs(d[c].corr(d[TARGET])) if d[c].nunique() > 1 else 0.0
        else:
            p = cramers_v(df[c], df[TARGET])
        p_val = round(float(np.nan_to_num(p)), 3)
        row = {
            "factor": c,
            "display_name": friendly_pair(c, descriptions),
            "type": "numeric" if is_num else "categorical",
            "placement_strength": p_val,
            "placement_meaning": strength_band(p_val),
        }
        if salary:
            ps = placed[[c, salary]].dropna()
            if len(ps) < 10:
                s = np.nan
            elif is_num:
                s = abs(stats.spearmanr(ps[c], ps[salary])[0]) if ps[c].nunique() > 1 else 0.0
            else:
                s = correlation_ratio(ps[c], ps[salary])
            s_val = round(float(np.nan_to_num(s)), 3) if not pd.isna(s) else np.nan
            row["salary_strength"] = s_val
            row["salary_meaning"] = strength_band(s_val)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("placement_strength", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 4. Machine learning
# --------------------------------------------------------------------------- #
def model_frame(df, numeric, categorical) -> pd.DataFrame:
    """Feature table for sklearn. Low-cardinality numbers are treated as categories."""
    X = df[numeric + categorical].copy()
    for c in categorical:
        X[c] = X[c].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return X


def make_preprocessor(numeric, categorical):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def _classifiers(seed):
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                                        max_depth=2, random_state=seed),
    }


def train_classifier(X, y, numeric, categorical, seed=42,
                     descriptions: dict[str, dict[str, str]] | None = None):
    """Compare 3 models. Pick the best by cross-validation, report on a held-out test set."""
    y = pd.Series(y).astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)
    if len(y) < 30 or y.value_counts().min() < 8:
        raise ValueError("Need at least 30 students and 8 examples of each outcome to train a model.")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    rows, fitted = [], {}
    for name, est in _classifiers(seed).items():
        pipe = Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", est)])
        cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy")
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        pred, proba = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
        rows.append({
            "model": name,
            "cv_accuracy": round(cv_scores.mean(), 3),
            "cv_std": round(cv_scores.std(), 3),
            "test_accuracy": round(accuracy_score(y_te, pred), 3),
            "test_f1": round(f1_score(y_te, pred), 3),
            "test_roc_auc": round(roc_auc_score(y_te, proba), 3),
            "train_seconds": round(fit_s, 3),
        })
        fitted[name] = pipe

    results = pd.DataFrame(rows)
    best = results.sort_values(["cv_accuracy", "test_accuracy"], ascending=False).iloc[0]["model"]
    pipe = fitted[best]

    pred, proba = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, proba)
    imp = permutation_importance(pipe, X_te, y_te, n_repeats=20, random_state=seed, scoring="roc_auc")
    importance = (pd.DataFrame({
        "factor": X.columns,
        "display_name": [friendly_pair(c, descriptions) for c in X.columns],
        "importance": imp.importances_mean,
        "std": imp.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True))

    return {
        "results": results,
        "best": best,
        "final_model": clone(pipe).fit(X, y),
        "confusion": confusion_matrix(y_te, pred, labels=[0, 1]),
        "roc": pd.DataFrame({"fpr": fpr, "tpr": tpr}),
        "importance": importance,
        "baseline_accuracy": round(max(y_te.mean(), 1 - y_te.mean()), 3),
        "n_train": len(X_tr), "n_test": len(X_te),
    }


def train_salary(X, salary: pd.Series, numeric, categorical, seed=42):
    """Predict salary for placed students (log-scaled so outliers do not dominate)."""
    m = salary.notna().values
    Xs, ys = X[m].reset_index(drop=True), salary[m].reset_index(drop=True)
    if len(ys) < 30:
        raise ValueError("Need at least 30 placed students with a salary to model salary.")

    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                               random_state=seed, n_jobs=-1),
    }
    cv = KFold(5, shuffle=True, random_state=seed)
    rows, pipes = [], {}
    for name, est in models.items():
        ttr = TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1)
        pipe = Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", ttr)])
        sc = cross_validate(pipe, Xs, ys, cv=cv,
                            scoring={"r2": "r2", "mae": "neg_mean_absolute_error"})
        rows.append({"model": name, "r2": round(sc["test_r2"].mean(), 3),
                     "mae": round(-sc["test_mae"].mean(), 0)})
        pipes[name] = pipe
    results = pd.DataFrame(rows)
    best = results.sort_values("r2", ascending=False).iloc[0]["model"]
    return {
        "results": results, "best": best,
        "final_model": clone(pipes[best]).fit(Xs, ys),
        "baseline_mae": round(float((ys - ys.median()).abs().mean()), 0),
        "n": len(ys),
    }


# --------------------------------------------------------------------------- #
# 5. Demo data (synthetic, same columns as the Kaggle file) - for testing only
# --------------------------------------------------------------------------- #
def make_demo_data(n=215, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clip = lambda a, lo, hi: np.clip(a, lo, hi).round(2)
    ssc, hsc = clip(rng.normal(67, 10, n), 40, 90), clip(rng.normal(66, 11, n), 40, 97)
    deg, mba = clip(rng.normal(66, 7, n), 50, 91), clip(rng.normal(62, 6, n), 51, 78)
    etest = clip(rng.normal(72, 13, n), 50, 98)
    workex = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
    logit = (0.09 * (ssc - 67) + 0.06 * (hsc - 66) + 0.10 * (deg - 66)
             + 0.03 * (mba - 62) + 1.0 * (workex == "Yes") + 0.8)
    placed = rng.random(n) < 1 / (1 + np.exp(-logit))
    salary = np.where(placed, 230000 + 3000 * (mba - 62) + 2500 * (etest - 72)
                      + rng.gamma(2, 25000, n), np.nan).round(-3)
    return pd.DataFrame({
        "sl_no": np.arange(1, n + 1),
        "gender": rng.choice(["M", "F"], n, p=[0.65, 0.35]),
        "ssc_p": ssc, "ssc_b": rng.choice(["Central", "Others"], n),
        "hsc_p": hsc, "hsc_b": rng.choice(["Central", "Others"], n),
        "hsc_s": rng.choice(["Commerce", "Science", "Arts"], n, p=[0.5, 0.4, 0.1]),
        "degree_p": deg,
        "degree_t": rng.choice(["Comm&Mgmt", "Sci&Tech", "Others"], n, p=[0.67, 0.27, 0.06]),
        "workex": workex, "etest_p": etest,
        "specialisation": rng.choice(["Mkt&Fin", "Mkt&HR"], n, p=[0.55, 0.45]),
        "mba_p": mba,
        "status": np.where(placed, "Placed", "Not Placed"),
        "salary": salary,
    })
