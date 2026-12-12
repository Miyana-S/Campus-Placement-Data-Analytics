"""Campus Placement Analytics - Streamlit dashboard.  Run:  streamlit run app.py"""
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

DEFAULT_FILE = Path(__file__).parent / "data" / "Placement_Data_Full_Class.csv"
INK, MUTED, LIGHT, ACCENT = "#2F4B6E", "#8A98A8", "#C9D1DA", "#B7793E"
PLACED, NOT_PLACED = "Placed", "Not placed"

st.set_page_config(page_title="Campus Placement Analytics", layout="wide")
st.markdown(
    """
    <style>
      [data-testid="stMetric"] {background:#F4F6F8; border:1px solid #E3E8EE;
                                border-radius:8px; padding:12px 16px;}
      [data-testid="stMetricLabel"] p {font-size:0.85rem; color:#5B6775;}
      h1 {font-weight:650; letter-spacing:-0.01em;}
      .block-container {padding-top:2.2rem; max-width:1280px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def style(fig, height=360):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(title=None, orientation="h", y=1.12, x=0))
    return fig


def label(col: str) -> str:
    return col.replace("_", " ")


@st.cache_data(show_spinner=False)
def read_file(name: str, content: bytes) -> pd.DataFrame:
    buf = io.BytesIO(content)
    return pd.read_excel(buf) if name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(buf)


@st.cache_resource(show_spinner="Training models...")
def fit_classifier(X, y, numeric, categorical):
    return core.train_classifier(X, y, list(numeric), list(categorical))


@st.cache_resource(show_spinner="Training salary model...")
def fit_salary(X, salary, numeric, categorical):
    return core.train_salary(X, salary, list(numeric), list(categorical))


# --------------------------------------------------------------------------- #
# Sidebar: data source and column mapping
# --------------------------------------------------------------------------- #
st.title("Campus Placement Analytics")
st.caption("Find out which factors relate to placement and salary, explore the data with SQL, "
           "and estimate a student's chances with a prediction model.")

with st.sidebar:
    st.subheader("Data")
    sources = (["Campus Recruitment (Kaggle)"] if DEFAULT_FILE.exists() else []) + \
              ["Upload my own file", "Demo data (synthetic)"]
    source = st.radio("Source", sources, label_visibility="collapsed")
    if source.startswith("Campus"):
        raw = read_file(DEFAULT_FILE.name, DEFAULT_FILE.read_bytes())
    elif source.startswith("Upload"):
        up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
        if up is None:
            st.info("Upload a table with one row per student. It needs a placement status "
                    "column and/or a salary column. Everything else is detected automatically.")
            st.stop()
        raw = read_file(up.name, up.getvalue())
    else:
        raw = core.make_demo_data()
        st.caption("Synthetic data with the Kaggle column layout. For testing only.")

df0 = core.prepare(raw)
sig = abs(hash(tuple(df0.columns))) % 10**8
guess_target, guess_salary = core.guess_columns(df0)
all_cols = list(df0.columns)

with st.sidebar:
    st.subheader("Column mapping")
    num_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df0[c])]
    sal_opts = ["(none)"] + num_cols
    sal_pick = st.selectbox("Salary column", sal_opts, key=f"sal{sig}",
                            index=sal_opts.index(guess_salary) if guess_salary in sal_opts else 0)
    salary = None if sal_pick == "(none)" else sal_pick

    DERIVE = "(placed = has a salary)"
    t_opts = ([DERIVE] if salary else []) + [c for c in all_cols if c != salary]
    t_default = guess_target if guess_target in t_opts else (DERIVE if salary else t_opts[0])
    t_pick = st.selectbox("Placement status column", t_opts, key=f"tgt{sig}",
                          index=t_opts.index(t_default))
    target, positive = (None, None) if t_pick == DERIVE else (t_pick, None)
    if target:
        values = list(df0[target].dropna().unique())
        positive = st.selectbox("Value that means 'placed'", values, key=f"pos{sig}{target}",
                                index=values.index(core.guess_positive(df0[target])),
                                format_func=str)

try:
    df = core.make_frame(df0, target, positive, salary)
except ValueError as e:
    st.error(str(e))
    st.stop()

exclude = [c for c in (target, salary) if c]
features, dropped = core.candidate_features(df, exclude)
with st.sidebar:
    chosen = st.multiselect("Factors to analyse", features, default=features, key=f"feat{sig}{target}{salary}",
                            help="Remove anything that is only known after placement (for example, "
                                 "company name), because it would leak the answer to the model.")
    if dropped:
        with st.expander(f"{len(dropped)} column(s) skipped"):
            for c, why in dropped.items():
                st.write(f"**{c}**: {why}")

if not chosen:
    st.warning("Select at least one factor in the sidebar.")
    st.stop()
if df[core.TARGET].nunique() < 2:
    st.error("Every student has the same placement outcome, so there is nothing to compare.")
    st.stop()

numeric, categorical = core.split_types(df, chosen)
con = core.to_sqlite(df)
factors = core.factor_table(df, numeric, categorical, salary)
view = df.assign(outcome=df[core.TARGET].map({1: PLACED, 0: NOT_PLACED}))
kind_of = {c: ("numeric" if c in numeric else "categorical") for c in chosen}

tab_over, tab_fac, tab_sql, tab_model, tab_pred = st.tabs(
    ["Overview", "Factors", "SQL explorer", "Prediction model", "Predict a student"])

# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
with tab_over:
    rate = df[core.TARGET].mean() * 100
    sal = df[salary].dropna() if salary else pd.Series(dtype=float)
    cols = st.columns(5 if salary else 3)
    cols[0].metric("Students", f"{len(df):,}")
    cols[1].metric("Placement rate", f"{rate:.1f}%")
    cols[2].metric("Factors analysed", len(chosen))
    if salary and len(sal):
        cols[3].metric("Median salary", f"{sal.median():,.0f}")
        cols[4].metric("Highest salary", f"{sal.max():,.0f}")

    st.markdown("#### Key findings")
    top = factors.head(3)["factor"].tolist()
    lines = [f"Strongest links with being placed: **{', '.join(label(c) for c in top)}**."]
    if salary and factors["salary_strength"].notna().any():
        stop_ = factors.sort_values("salary_strength", ascending=False).head(3)["factor"].tolist()
        lines.append(f"Strongest links with salary among placed students: "
                     f"**{', '.join(label(c) for c in stop_)}**.")
    g, _ = core.group_summary(con, top[0], kind_of[top[0]], salary)
    if len(g) > 1:
        hi, lo = g.sort_values("placement_rate").iloc[-1], g.sort_values("placement_rate").iloc[0]
        lines.append(f"For **{label(top[0])}**, the group *{hi['grp']}* was placed "
                     f"{hi['placement_rate']:.0f}% of the time, against {lo['placement_rate']:.0f}% "
                     f"for *{lo['grp']}*.")
    for ln in lines:
        st.markdown(f"- {ln}")
    st.caption("Strength runs from 0 (no link) to 1 (perfect link). A link is not proof of cause.")

    c1, c2 = st.columns(2)
    counts = view["outcome"].value_counts().reindex([PLACED, NOT_PLACED]).dropna().reset_index()
    counts.columns = ["outcome", "students"]
    fig = px.bar(counts, x="outcome", y="students", color="outcome", text="students",
                 color_discrete_map={PLACED: INK, NOT_PLACED: LIGHT}, title="Placement outcome")
    c1.plotly_chart(style(fig, 330).update_layout(showlegend=False, xaxis_title=None),
                    width="stretch")
    if salary and len(sal):
        fig = px.histogram(sal, nbins=20, title="Salary distribution (placed students)",
                           color_discrete_sequence=[INK])
        c2.plotly_chart(style(fig, 330).update_layout(showlegend=False, xaxis_title="Salary",
                                                      yaxis_title="Students"), width="stretch")
    with st.expander("Preview the data"):
        st.dataframe(df.drop(columns=[core.TARGET]), width="stretch", height=300)
        miss = df[chosen].isna().mean().mul(100).round(1)
        if miss.any():
            st.caption("Missing values (%) in analysed columns: " +
                       ", ".join(f"{label(k)} {v}" for k, v in miss[miss > 0].items()) +
                       ". The model fills them in automatically.")

# --------------------------------------------------------------------------- #
# Factors
# --------------------------------------------------------------------------- #
with tab_fac:
    has_sal = bool(salary) and factors["salary_strength"].notna().any()
    c1, c2 = st.columns(2) if has_sal else (st.container(), None)
    d = factors.sort_values("placement_strength")
    fig = px.bar(d, x="placement_strength", y="factor", orientation="h", color="type",
                 title="Link with placement",
                 color_discrete_map={"numeric": INK, "categorical": MUTED})
    c1.plotly_chart(style(fig, max(300, 28 * len(d) + 90)).update_layout(
        xaxis_title="Strength (0 to 1)", yaxis_title=None), width="stretch")
    if has_sal:
        d = factors.dropna(subset=["salary_strength"]).sort_values("salary_strength")
        fig = px.bar(d, x="salary_strength", y="factor", orientation="h", color="type",
                     title="Link with salary (placed students)",
                     color_discrete_map={"numeric": INK, "categorical": MUTED})
        c2.plotly_chart(style(fig, max(300, 28 * len(d) + 90)).update_layout(
            xaxis_title="Strength (0 to 1)", yaxis_title=None), width="stretch")
    st.caption("Numeric factors use correlation; categorical factors use Cramér's V (placement) "
               "and the correlation ratio (salary).")

    st.markdown("#### Look closer at one factor")
    pick = st.selectbox("Factor", factors["factor"].tolist(), format_func=label)
    grp, sql_text = core.group_summary(con, pick, kind_of[pick], salary)
    a, b = st.columns(2)
    fig = px.bar(grp, x="grp", y="placement_rate", text="placement_rate",
                 hover_data=["students", "placed"], color_discrete_sequence=[INK],
                 title="Placement rate (%) by group")
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    a.plotly_chart(style(fig, 340).update_layout(xaxis_title=label(pick), yaxis_title="Placed (%)",
                                                 yaxis_range=[0, 110]), width="stretch")
    if kind_of[pick] == "numeric":
        fig = px.box(view, x="outcome", y=pick, color="outcome", points="outliers",
                     category_orders={"outcome": [PLACED, NOT_PLACED]},
                     color_discrete_map={PLACED: INK, NOT_PLACED: MUTED},
                     title=f"{label(pick)} by outcome")
        b.plotly_chart(style(fig, 340).update_layout(showlegend=False, xaxis_title=None),
                       width="stretch")
    elif salary and "avg_salary" in grp and grp["avg_salary"].notna().any():
        fig = px.bar(grp, x="grp", y="avg_salary", color_discrete_sequence=[ACCENT],
                     title="Average salary by group")
        b.plotly_chart(style(fig, 340).update_layout(xaxis_title=label(pick), yaxis_title="Salary"),
                       width="stretch")
    else:
        b.dataframe(grp, width="stretch", hide_index=True)
    if kind_of[pick] == "numeric" and salary:
        st.dataframe(grp, width="stretch", hide_index=True)
    with st.expander("SQL behind this view"):
        st.code(sql_text, language="sql")

# --------------------------------------------------------------------------- #
# SQL explorer
# --------------------------------------------------------------------------- #
with tab_sql:
    st.write(f"Your data is loaded into an in-memory SQLite table named `{core.TABLE}`. "
             f"`{core.TARGET}` is 1 for placed students and 0 otherwise. Only SELECT queries run.")
    with st.expander("Table schema"):
        schema = pd.read_sql_query(f"PRAGMA table_info({core.TABLE})", con)[["name", "type"]]
        st.dataframe(schema, width="stretch", hide_index=True)

    examples = {"Overall summary": f"SELECT COUNT(*) AS students,\n       ROUND(100.0 * AVG({core.TARGET}), 1) AS placement_rate"
                + (f",\n       ROUND(AVG({core.q(salary)}), 0) AS avg_salary" if salary else "")
                + f"\nFROM {core.TABLE}"}
    if categorical:
        examples[f"By {label(categorical[0])}"] = core.group_sql(categorical[0], "categorical", salary)
    if numeric:
        examples[f"Quartiles of {label(factors[factors['type'] == 'numeric'].iloc[0]['factor'])}"] = \
            core.group_sql(factors[factors["type"] == "numeric"].iloc[0]["factor"], "numeric", salary)
    if salary:
        examples["Top 10 salaries"] = (f"SELECT *\nFROM {core.TABLE}\nWHERE {core.q(salary)} IS NOT NULL\n"
                                       f"ORDER BY {core.q(salary)} DESC\nLIMIT 10")
    choice = st.selectbox("Start from an example", list(examples))
    sql = st.text_area("Query", examples[choice], height=210, key=f"sql_{choice}_{sig}")
    if st.button("Run query", type="primary"):
        try:
            out, ms = core.run_sql(con, sql)
            st.caption(f"{len(out):,} row(s) in {ms:.1f} ms")
            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button("Download result (CSV)", out.to_csv(index=False), "query_result.csv")
        except Exception as e:  # show SQL errors to the user
            st.error(f"Query failed: {e}")

# --------------------------------------------------------------------------- #
# Prediction model
# --------------------------------------------------------------------------- #
X = core.model_frame(df, numeric, categorical)
with tab_model:
    try:
        clf = fit_classifier(X, df[core.TARGET], tuple(numeric), tuple(categorical))
    except ValueError as e:
        clf = None
        st.warning(str(e))
    if clf:
        res = clf["results"]
        best = res[res["model"] == clf["best"]].iloc[0]
        m = st.columns(4)
        m[0].metric("Best model", clf["best"])
        m[1].metric("Test accuracy", f"{best['test_accuracy'] * 100:.1f}%")
        m[2].metric("Cross-validated accuracy", f"{best['cv_accuracy'] * 100:.1f}%",
                    f"± {best['cv_std'] * 100:.1f}", delta_color="off")
        m[3].metric("Always guess the majority", f"{clf['baseline_accuracy'] * 100:.1f}%")
        st.caption(f"The data was split into {clf['n_train']} training and {clf['n_test']} test students. "
                   "Models were chosen using 5-fold cross-validation on the training part only; "
                   "test accuracy is measured on students the model never saw.")

        st.markdown("#### Model comparison")
        st.dataframe(res.rename(columns=lambda c: c.replace("_", " ")), width="stretch",
                     hide_index=True)
        c1, c2 = st.columns(2)
        long = res.melt(id_vars="model", value_vars=["cv_accuracy", "test_accuracy", "test_roc_auc"],
                        var_name="metric", value_name="score")
        long["metric"] = long["metric"].str.replace("_", " ")
        fig = px.bar(long, x="model", y="score", color="metric", barmode="group",
                     color_discrete_sequence=[INK, MUTED, LIGHT], title="Scores by model")
        c1.plotly_chart(style(fig, 340).update_layout(xaxis_title=None, yaxis_range=[0, 1.05]),
                        width="stretch")
        cm = clf["confusion"]
        fig = px.imshow(cm, text_auto=True, x=[NOT_PLACED, PLACED], y=[NOT_PLACED, PLACED],
                        color_continuous_scale=["#F4F6F8", INK], title=f"Confusion matrix ({clf['best']})")
        c2.plotly_chart(style(fig, 340).update_layout(xaxis_title="Predicted", yaxis_title="Actual",
                                                      coloraxis_showscale=False), width="stretch")

        c3, c4 = st.columns(2)
        imp = clf["importance"].head(12).sort_values("importance")
        fig = px.bar(imp, x="importance", y="factor", orientation="h", error_x="std",
                     color_discrete_sequence=[INK], title="What the model relies on")
        c3.plotly_chart(style(fig, 340).update_layout(xaxis_title="Drop in ROC-AUC when shuffled",
                                                      yaxis_title=None), width="stretch")
        roc = clf["roc"]
        fig = go.Figure([go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=INK, width=3),
                                    name="Model"),
                         go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=LIGHT, dash="dash"),
                                    name="Random guess")])
        fig.update_layout(title="ROC curve (test set)", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        c4.plotly_chart(style(fig, 340), width="stretch")

    sal_model = None
    if salary:
        st.markdown("#### Salary model (placed students)")
        try:
            sal_model = fit_salary(X, df[salary], tuple(numeric), tuple(categorical))
            st.dataframe(sal_model["results"].rename(columns={"r2": "R²", "mae": "mean abs. error"}),
                         width="stretch", hide_index=True)
            st.caption(f"5-fold cross-validation on {sal_model['n']} placed students. Predicting the "
                       f"median salary for everyone would give an error of {sal_model['baseline_mae']:,.0f}. "
                       "An R² near 0 means the factors explain little of the salary.")
        except ValueError as e:
            st.info(str(e))

# --------------------------------------------------------------------------- #
# Predict
# --------------------------------------------------------------------------- #
with tab_pred:
    if not clf:
        st.info("Train a model first (see the Prediction model tab).")
    else:
        st.write("Enter a student's details. Values start at the typical value in your data.")
        with st.form("predict"):
            grid = st.columns(3)
            entry = {}
            for i, c in enumerate(chosen):
                with grid[i % 3]:
                    if c in numeric:
                        s = df[c].dropna()
                        entry[c] = st.number_input(label(c), float(s.min()), float(s.max()),
                                                   float(s.median()))
                    else:
                        opts = sorted(df[c].dropna().astype(str).unique())
                        mode = df[c].dropna().astype(str).mode().iloc[0]
                        entry[c] = st.selectbox(label(c), opts, index=opts.index(mode))
            go_btn = st.form_submit_button("Predict", type="primary")
        if go_btn:
            row = pd.DataFrame([entry])[numeric + categorical]
            p = float(clf["final_model"].predict_proba(row)[0, 1])
            r1, r2 = st.columns(2)
            r1.metric("Chance of placement", f"{p * 100:.0f}%")
            r1.progress(min(max(p, 0.0), 1.0))
            r1.caption("Likely to be placed." if p >= 0.5 else "Less likely to be placed.")
            if sal_model:
                est = float(sal_model["final_model"].predict(row)[0])
                r2.metric("Expected salary if placed", f"{est:,.0f}")
                r2.caption(f"Typical error is around {sal_model['results'].set_index('model').loc[sal_model['best'], 'mae']:,.0f}.")
            st.caption("This is a statistical estimate from past students, not a guarantee.")
