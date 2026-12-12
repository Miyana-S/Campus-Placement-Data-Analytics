"""
core.py - all the logic for the project (no UI code here).

Pipeline:  raw table -> clean -> SQLite (SQL analysis) -> factor ranking -> ML models

Everything is driven by the columns that exist in the data, so the same code
works for the Kaggle Campus Recruitment dataset and for any similar file.
"""
from __future__ import annotations

import re
import sqlite3
import time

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
MAX_CATEGORIES = 30  # categorical columns with more values than this are dropped
POSITIVE_WORDS = {"placed", "yes", "y", "true", "1", "1.0", "selected", "hired",
                  "offered", "employed", "success"}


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
# 2. SQL layer (SQLite, in memory)
# --------------------------------------------------------------------------- #
def q(col: str) -> str:
    """Quote a column name for SQL."""
    return '"' + col.replace('"', '""') + '"'


def to_sqlite(df: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql(TABLE, con, index=False)
    return con


def run_sql(con: sqlite3.Connection, sql: str):
    """Run one read-only SELECT. Returns (DataFrame, milliseconds)."""
    s = sql.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", s, re.I) or ";" in s:
        raise ValueError("Only a single SELECT query is allowed.")
    con.execute("PRAGMA query_only = ON")
    t0 = time.perf_counter()
    out = pd.read_sql_query(s, con)
    return out, (time.perf_counter() - t0) * 1000


def group_sql(col: str, kind: str, salary: str | None) -> str:
    """SQL that shows placement rate (and average salary) for each group of one factor."""
    if kind == "numeric":
        sal_in = f", {q(salary)} AS sal" if salary else ""
        sal_out = ",\n       ROUND(AVG(sal), 0) AS avg_salary" if salary else ""
        return f"""WITH ranked AS (
  SELECT {TARGET}{sal_in}, {q(col)} AS v,
         NTILE(4) OVER (ORDER BY {q(col)}) AS quartile
  FROM {TABLE}
  WHERE {q(col)} IS NOT NULL
)
SELECT 'Q' || quartile || ' (' || ROUND(MIN(v), 1) || ' to ' || ROUND(MAX(v), 1) || ')' AS grp,
       COUNT(*) AS students,
       SUM({TARGET}) AS placed,
       ROUND(100.0 * SUM({TARGET}) / COUNT(*), 1) AS placement_rate{sal_out}
FROM ranked
GROUP BY quartile
ORDER BY quartile"""
    sal_out = f",\n       ROUND(AVG({q(salary)}), 0) AS avg_salary" if salary else ""
    return f"""SELECT CAST({q(col)} AS TEXT) AS grp,
       COUNT(*) AS students,
       SUM({TARGET}) AS placed,
       ROUND(100.0 * SUM({TARGET}) / COUNT(*), 1) AS placement_rate{sal_out}
FROM {TABLE}
WHERE {q(col)} IS NOT NULL
GROUP BY {q(col)}
ORDER BY placement_rate DESC"""


def group_summary(con, col, kind, salary):
    sql = group_sql(col, kind, salary)
    return pd.read_sql_query(sql, con), sql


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


def factor_table(df, numeric, categorical, salary):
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
        row = {"factor": c, "type": "numeric" if is_num else "categorical",
               "placement_strength": round(float(np.nan_to_num(p)), 3)}
        if salary:
            ps = placed[[c, salary]].dropna()
            if len(ps) < 10:
                s = np.nan
            elif is_num:
                s = abs(stats.spearmanr(ps[c], ps[salary])[0]) if ps[c].nunique() > 1 else 0.0
            else:
                s = correlation_ratio(ps[c], ps[salary])
            row["salary_strength"] = round(float(np.nan_to_num(s)), 3)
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


def train_classifier(X, y, numeric, categorical, seed=42):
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
    importance = (pd.DataFrame({"factor": X.columns, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    return {
        "results": results,
        "best": best,
        "final_model": clone(pipe).fit(X, y),  # refit on all rows for predictions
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
