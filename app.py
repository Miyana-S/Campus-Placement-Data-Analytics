"""Campus Placement Analytics - Streamlit dashboard.  Run:  streamlit run app.py"""
import html
import io
from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

DEFAULT_FILE = Path(__file__).parent / "data" / "Placement_Data_Full_Class.csv"

# Light & Airy Warm Milk-Cream Palette
CREAM = "#FCFBF8"
ALABASTER = "#F7F4EE"
WHITE = "#FFFFFF"
BORDER = "#ECE6DC"
NAVY = "#3D5E8C"
APRICOT = "#D99B66"
TAUPE = "#B5A89A"
PALE_SAND = "#EAE2D6"
INK = "#342E28"
MUTED_TEXT = "#766C62"

PLACED, NOT_PLACED = "Placed", "Not placed"

st.set_page_config(page_title="Campus Placement Analytics", layout="wide")
st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] {{
          font-family: 'Plus Jakarta Sans', 'Segoe UI', Arial, sans-serif;
          color: {INK};
      }}

      .stApp {{
          background-color: {CREAM};
      }}

      [data-testid="stSidebar"] {{
          background-color: {ALABASTER};
          border-right: 1px solid {BORDER};
      }}

      .block-container {{
          padding-top: 3.2rem;
          padding-bottom: 3rem;
          max-width: 1280px;
      }}

      h1, h2, h3 {{
          font-family: 'Playfair Display', Georgia, serif !important;
          color: {INK} !important;
          letter-spacing: -0.01em;
      }}

      /* Light Airy Hero Banner */
      .hero-banner {{
          background: linear-gradient(135deg, #FFFFFF 0%, #FAF7F1 100%);
          border: 1px solid {BORDER};
          border-radius: 18px;
          padding: 24px 30px;
          margin-bottom: 1.25rem;
          box-shadow: 0 4px 20px rgba(52, 46, 40, 0.035);
      }}
      .hero-eyebrow {{
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.14em;
          text-transform: uppercase;
          color: {NAVY};
          margin-bottom: 6px;
      }}
      .hero-title {{
          font-family: 'Playfair Display', Georgia, serif;
          font-size: 2.1rem;
          font-weight: 700;
          color: {INK};
          line-height: 1.15;
          margin: 0 0 8px 0;
      }}
      .hero-subtitle {{
          font-size: 0.96rem;
          color: {MUTED_TEXT};
          line-height: 1.55;
          margin: 0 0 12px 0;
          max-width: 820px;
      }}
      .status-pill {{
          display: inline-flex;
          align-items: center;
          gap: 7px;
          font-size: 0.78rem;
          font-weight: 600;
          padding: 5px 12px;
          border-radius: 999px;
          border: 1px solid {BORDER};
      }}
      .status-pill.connected {{
          background-color: #F2F9F4;
          border-color: #CFE6D6;
          color: #266041;
      }}
      .status-pill.fallback {{
          background-color: #FCF6EE;
          border-color: #EEDBC3;
          color: #8A5A2B;
      }}

      /* Bright White Metric Cards */
      [data-testid="stMetric"] {{
          background: {WHITE};
          border: 1px solid {BORDER};
          border-top: 2px solid {APRICOT};
          border-radius: 14px;
          padding: 14px 18px;
          box-shadow: 0 2px 10px rgba(52, 46, 40, 0.025);
      }}
      [data-testid="stMetricLabel"] p {{
          font-size: 0.78rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: {MUTED_TEXT};
      }}
      [data-testid="stMetricValue"] {{
          font-family: 'Playfair Display', Georgia, serif;
          color: {INK};
      }}

      /* Airy Stakeholder Insight Cards */
      .insight-card {{
          background: {WHITE};
          border: 1px solid {BORDER};
          border-radius: 14px;
          padding: 17px 20px;
          margin-bottom: 0.9rem;
          box-shadow: 0 2px 12px rgba(52, 46, 40, 0.025);
      }}
      .insight-card.navy {{ border-left: 3.5px solid {NAVY}; }}
      .insight-card.apricot {{ border-left: 3.5px solid {APRICOT}; }}
      .insight-card.taupe {{ border-left: 3.5px solid {TAUPE}; }}

      .framed-card {{
          background: {WHITE};
          border: 1px solid {BORDER};
          border-top: 3px solid {TAUPE};
          border-radius: 14px;
          padding: 18px 20px;
          height: 100%;
          box-shadow: 0 2px 12px rgba(52, 46, 40, 0.03);
      }}
      .framed-card.frame-navy {{ border-top-color: {NAVY}; }}
      .framed-card.frame-apricot {{ border-top-color: {APRICOT}; }}
      .framed-card.frame-taupe {{ border-top-color: #C7BBB0; }}

      .card-eyebrow {{
          font-size: 0.70rem;
          font-weight: 700;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          color: {NAVY};
          margin-bottom: 6px;
      }}
      .card-body {{
          font-size: 0.94rem;
          line-height: 1.55;
          color: {INK};
      }}
      .card-body ul {{
          margin: 6px 0 0 0;
          padding-left: 1.15rem;
      }}
      .card-body li {{
          margin-bottom: 5px;
      }}

      .section-eyebrow {{
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.13em;
          text-transform: uppercase;
          color: #B97E4B;
          margin-top: 0.6rem;
          margin-bottom: 2px;
      }}

      /* Light Pill Tabs */
      .stTabs [data-baseweb="tab-list"] {{
          background-color: {ALABASTER};
          border: 1px solid {BORDER};
          border-radius: 14px;
          padding: 5px;
          gap: 6px;
      }}
      .stTabs [data-baseweb="tab"] {{
          border-radius: 10px;
          padding: 8px 18px;
          font-weight: 600;
          font-size: 0.90rem;
          color: {MUTED_TEXT};
          background-color: transparent;
      }}
      .stTabs [aria-selected="true"] {{
          background-color: {WHITE} !important;
          color: {NAVY} !important;
          box-shadow: 0 2px 8px rgba(52, 46, 40, 0.05);
      }}
      .stTabs [data-baseweb="tab-highlight"] {{
          display: none;
      }}

      /* Buttons & Expanders */
      .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
          background-color: {NAVY};
          color: {WHITE};
          border-radius: 999px;
          border: none;
          padding: 0.48rem 1.45rem;
          font-weight: 600;
      }}
      .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
          background-color: #304C73;
      }}
      [data-testid="stExpander"] {{
          background-color: {WHITE};
          border: 1px solid {BORDER};
          border-radius: 12px;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def _md_inline_to_html(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    return escaped


def render_insight_card(eyebrow: str, lines: list[str] | str, tone: str = "navy"):
    if isinstance(lines, str):
        body = f"<p style='margin:0;'>{_md_inline_to_html(lines)}</p>"
    else:
        items = "".join(f"<li>{_md_inline_to_html(ln)}</li>" for ln in lines)
        body = f"<ul>{items}</ul>"
    st.markdown(
        f"""
        <div class="insight-card {tone}">
          <div class="card-eyebrow">{html.escape(eyebrow)}</div>
          <div class="card-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_framed_card(eyebrow: str, body_text: str, frame: str = "frame-taupe"):
    st.markdown(
        f"""
        <div class="framed-card {frame}">
          <div class="card-eyebrow">{html.escape(eyebrow)}</div>
          <div class="card-body">{_md_inline_to_html(body_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style(fig, height=360, has_legend=False):
    """Apply light warm aesthetic and guarantee chart titles never collide with legends."""
    top_margin = 88 if has_legend else 58
    fig.update_layout(
        template="simple_white",
        height=height,
        margin=dict(l=16, r=16, t=top_margin, b=22),
        font=dict(family="Plus Jakarta Sans, Segoe UI, Arial, sans-serif", size=13, color=INK),
        title=dict(
            font=dict(family="Playfair Display, Georgia, serif", size=17, color=INK),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
            yref="container",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            title=None,
            orientation="h",
            y=1.02,
            yanchor="bottom",
            x=0.0,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(linecolor=BORDER, tickcolor=BORDER, gridcolor="#F3EEE5", automargin=True)
    fig.update_yaxes(linecolor=BORDER, tickcolor=BORDER, gridcolor="#F3EEE5", automargin=True)
    return fig


@st.cache_data(show_spinner=False)
def read_file(name: str, content: bytes) -> pd.DataFrame:
    buf = io.BytesIO(content)
    return pd.read_excel(buf) if name.lower().endswith((".xlsx", ".xls")) else pd.read_csv(buf)


@st.cache_data(show_spinner=False)
def interpret_schema(df_sample: pd.DataFrame, cols: tuple[str, ...], use_llm: bool,
                     llm_url: str, llm_model: str | None):
    return core.analyze_columns(df_sample, list(cols), use_llm=use_llm,
                                llm_url=llm_url, llm_model=llm_model)


@st.cache_resource(show_spinner=False)
def fit_classifier(X, y, numeric, categorical, _descriptions):
    return core.train_classifier(X, y, list(numeric), list(categorical), descriptions=_descriptions)


@st.cache_resource(show_spinner=False)
def fit_salary(X, salary, numeric, categorical):
    return core.train_salary(X, salary, list(numeric), list(categorical))


# --------------------------------------------------------------------------- #
# Sidebar: data source, local LLM connection status, and column mapping
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Data Source")
    if DEFAULT_FILE.exists():
        sources = ["Campus Recruitment (Kaggle)", "Demo data (synthetic)", "Upload my own file"]
    else:
        sources = ["Demo data (synthetic)", "Upload my own file"]
    source = st.radio("Source", sources, label_visibility="collapsed")
    if source.startswith("Campus"):
        raw = read_file(DEFAULT_FILE.name, DEFAULT_FILE.read_bytes())
    elif source.startswith("Upload"):
        up = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
        if up is None:
            st.info("Upload a student table (CSV or Excel). Column meanings and placement outcomes are detected automatically.")
            st.stop()
        raw = read_file(up.name, up.getvalue())
    else:
        raw = core.make_demo_data()
        st.caption("Showing synthetic demo data (matching the Kaggle layout) so you can explore right away, or upload your own CSV/Excel above.")

    with st.expander("Term Interpreter", expanded=True):
        use_local_llm = st.checkbox("Auto-detect local Ollama LLM", value=True,
                                    help="Connects to a local Ollama server if running; "
                                         "otherwise uses the built-in data-driven profiler.")
        ollama_url = st.text_input("Local Ollama URL", value=core.DEFAULT_OLLAMA_URL)
        detected_models = core.detect_ollama_models(ollama_url) if use_local_llm else []
        selected_model = None
        if use_local_llm and detected_models:
            selected_model = st.selectbox("Local LLM model", detected_models)
        if st.button("Re-check / Retry LLM"):
            interpret_schema.clear()
            st.rerun()
        status_slot = st.empty()

hero_slot = st.empty()
hero_slot.markdown(
    """
    <div class="hero-banner">
      <div class="hero-eyebrow">Campus Placement Intelligence</div>
      <div class="hero-title">Campus Placement Analytics</div>
      <p class="hero-subtitle">
        Explore what drives student placements and compensation alongside
        statistical benchmarks, background SQL reports, and predictive modelling.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)
spinner_slot = st.empty()

df0 = core.prepare(raw)
sig = abs(hash(tuple(df0.columns))) % 10**8
with spinner_slot:
    with st.spinner("Analysing column meanings..."):
        descriptions, interpreter_engine = interpret_schema(
            df0, tuple(df0.columns), use_local_llm, ollama_url, selected_model
        )
spinner_slot.empty()
llm_connected = interpreter_engine.startswith("Local LLM")
ollama_reachable = bool(use_local_llm and detected_models)

with status_slot.container():
    if llm_connected:
        st.success(f"Active: {interpreter_engine}")
    elif ollama_reachable:
        st.warning(f"Ollama connected ({selected_model}), but fell back: {interpreter_engine}")
    elif use_local_llm:
        st.info("Local LLM not detected — using Built-in Data Profiler.")
    else:
        st.info("Local LLM disabled — using Built-in Data Profiler.")

if llm_connected:
    pill_cls, pill_dot = "connected", "●"
    pill_text = f"Connected: {interpreter_engine}"
elif ollama_reachable:
    pill_cls, pill_dot = "fallback", "◐"
    pill_text = f"Ollama connected ({selected_model}) · Fallback active (see sidebar)"
else:
    pill_cls, pill_dot = "fallback", "○"
    pill_text = "Local LLM offline · Running Built-in Data Profiler"

hero_slot.markdown(
    f"""
    <div class="hero-banner">
      <div class="hero-eyebrow">Campus Placement Intelligence</div>
      <div class="hero-title">Campus Placement Analytics</div>
      <p class="hero-subtitle">
        Explore what drives student placements and compensation alongside
        statistical benchmarks, background SQL reports, and predictive modelling.
      </p>
      <div class="status-pill {pill_cls}">{pill_dot} {html.escape(pill_text)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def label(col: str) -> str:
    return core.friendly_pair(col, descriptions)


guess_target, guess_salary = core.guess_columns(df0)
all_cols = list(df0.columns)

with st.sidebar:
    st.markdown("### Column Setup")
    num_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df0[c])]
    sal_opts = ["(none)"] + num_cols
    sal_pick = st.selectbox("Salary column", sal_opts, key=f"sal{sig}",
                            index=sal_opts.index(guess_salary) if guess_salary in sal_opts else 0,
                            format_func=lambda c: c if c == "(none)" else label(c))
    salary = None if sal_pick == "(none)" else sal_pick

    DERIVE = "(placed = has a salary)"
    t_opts = ([DERIVE] if salary else []) + [c for c in all_cols if c != salary]
    t_default = guess_target if guess_target in t_opts else (DERIVE if salary else t_opts[0])
    t_pick = st.selectbox("Placement status column", t_opts, key=f"tgt{sig}",
                          index=t_opts.index(t_default),
                          format_func=lambda c: c if c == DERIVE else label(c))
    target, positive = (None, None) if t_pick == DERIVE else (t_pick, None)
    if target:
        values = list(df0[target].dropna().unique())
        positive = st.selectbox("Value meaning 'placed'", values, key=f"pos{sig}{target}",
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
    chosen = st.multiselect("Factors to analyse", features, default=features,
                            key=f"feat{sig}{target}{salary}",
                            format_func=label,
                            help="Exclude columns only known after hiring (e.g., employer name) to prevent data leakage.")
    if dropped:
        with st.expander(f"{len(dropped)} column(s) automatically skipped"):
            for c, why in dropped.items():
                st.write(f"**{label(c)}**: {why}")

if not chosen:
    st.warning("Select at least one factor in the sidebar.")
    st.stop()
if df[core.TARGET].nunique() < 2:
    st.error("Every student has the same placement outcome, so there is nothing to compare.")
    st.stop()

numeric, categorical = core.split_types(df, chosen)
con = core.to_sqlite(df)
factors = core.factor_table(df, numeric, categorical, salary, descriptions=descriptions)
view = df.assign(outcome=df[core.TARGET].map({1: PLACED, 0: NOT_PLACED}))
kind_of = {c: ("numeric" if c in numeric else "categorical") for c in chosen}

tab_over, tab_fac, tab_rep, tab_model, tab_pred = st.tabs(
    ["Overview", "Factors & Drivers", "Reports (Database)", "Prediction Model", "Predict a Student"])

# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
with tab_over:
    rate = df[core.TARGET].mean() * 100
    placed_n = int(df[core.TARGET].sum())
    sal = df[salary].dropna() if salary else pd.Series(dtype=float)

    cols = st.columns(5 if salary else 3)
    cols[0].metric("Students Analysed", f"{len(df):,}")
    cols[1].metric("Placement Rate", f"{rate:.1f}%", f"{placed_n:,} placed", delta_color="off")
    cols[2].metric("Factors Reviewed", len(chosen))
    if salary and len(sal):
        cols[3].metric("Average Salary", f"{sal.mean():,.0f}")
        cols[4].metric("Highest Offer", f"{sal.max():,.0f}")

    st.markdown('<div class="section-eyebrow">Executive Summary</div>', unsafe_allow_html=True)
    top = factors.head(3)["factor"].tolist()
    lines = [
        f"Overall, **{rate:.1f}%** of students (**{placed_n}** out of **{len(df)}**) secured placement.",
        f"The strongest drivers linked to placement are **{', '.join(label(c) for c in top)}**.",
    ]
    if salary and factors["salary_strength"].notna().any():
        stop_ = factors.sort_values("salary_strength", ascending=False).head(3)["factor"].tolist()
        lines.append(f"Among placed graduates, pay varies most with **{', '.join(label(c) for c in stop_)}**.")
    lines.append(core.explain_factor_insight(con, top[0], kind_of[top[0]],
                                             float(factors.iloc[0]["placement_strength"]),
                                             salary, descriptions=descriptions))
    render_insight_card("Key Insights", lines, tone="navy")

    c1, c2 = st.columns(2)
    counts = view["outcome"].value_counts().reindex([PLACED, NOT_PLACED]).dropna().reset_index()
    counts.columns = ["outcome", "students"]
    fig = px.bar(counts, x="outcome", y="students", color="outcome", text="students",
                 color_discrete_map={PLACED: NAVY, NOT_PLACED: PALE_SAND}, title="Placement Outcome Breakdown")
    fig.update_traces(textposition="outside")
    c1.plotly_chart(style(fig, 340, has_legend=False).update_layout(showlegend=False, xaxis_title=None,
                                                                     yaxis_title="Students",
                                                                     yaxis_range=[0, counts["students"].max() * 1.18]),
                    width="stretch")

    if salary and len(sal):
        fig = px.histogram(sal, nbins=20, title="Salary Distribution (Placed Students)",
                           color_discrete_sequence=[APRICOT])
        c2.plotly_chart(style(fig, 340, has_legend=False).update_layout(showlegend=False, xaxis_title="Offered Salary",
                                                                         yaxis_title="Students"),
                        width="stretch")

    st.markdown('<div class="section-eyebrow">Automated Schema Analysis</div>', unsafe_allow_html=True)
    st.markdown("#### Column Details")
    st.caption(f"Analysed automatically via **{interpreter_engine}** so technical column abbreviations made understandable immediately.")
    dict_df = core.column_dictionary(df, [c for c in df.columns if c != core.TARGET], descriptions=descriptions)
    st.dataframe(dict_df, width="stretch", hide_index=True)

    with st.expander("Terms Used in This Dashboard"):
        glossary_df = pd.DataFrame(
            core.TECHNICAL_GLOSSARY,
            columns=["Dashboard Term", "Statistical / Technical Method", "What It Means"],
        )
        st.dataframe(glossary_df, width="stretch", hide_index=True)

    with st.expander("Preview Student Records"):
        display_df = df.drop(columns=[core.TARGET]).rename(columns=lambda c: label(c))
        st.dataframe(display_df, width="stretch", height=300)
        miss = df[chosen].isna().mean().mul(100).round(1)
        if miss.any():
            st.caption("Missing values (%) handled automatically during modelling: " +
                       ", ".join(f"{label(k)} ({v}%)" for k, v in miss[miss > 0].items()))

# --------------------------------------------------------------------------- #
# Factors & Drivers
# --------------------------------------------------------------------------- #
with tab_fac:
    st.markdown('<div class="section-eyebrow">Driver Factor Ranking</div>', unsafe_allow_html=True)
    has_sal = bool(salary) and factors["salary_strength"].notna().any()
    c1, c2 = st.columns(2) if has_sal else (st.container(), None)

    d = factors.sort_values("placement_strength")
    fig = px.bar(d, x="placement_strength", y="display_name", orientation="h", color="type",
                 title="Which Factors Relate Most to Placement?",
                 labels={"type": "Data type", "display_name": "Factor", "placement_strength": "Strength (0 to 1)"},
                 color_discrete_map={"numeric": NAVY, "categorical": APRICOT})
    c1.plotly_chart(style(fig, max(350, 32 * len(d) + 110), has_legend=True).update_layout(
        xaxis_title="Relationship Strength \n(0 = none, 1 = perfect)", yaxis_title=None, xaxis_range=[0, 1.0]),
        width="stretch")

    if has_sal:
        d_sal = factors.dropna(subset=["salary_strength"]).sort_values("salary_strength")
        fig = px.bar(d_sal, x="salary_strength", y="display_name", orientation="h", color="type",
                     title="Which Factors Relate Most to Salary?",
                     labels={"type": "Data type", "display_name": "Factor", "salary_strength": "Strength (0 to 1)"},
                     color_discrete_map={"numeric": NAVY, "categorical": APRICOT})
        c2.plotly_chart(style(fig, max(350, 32 * len(d_sal) + 110), has_legend=True).update_layout(
            xaxis_title="Relationship Strength \n(0 = none, 1 = perfect)", yaxis_title=None, xaxis_range=[0, 1.0]),
            width="stretch")

    st.caption("Technical note: numeric factors use correlation; categorical factors use Cramér's V (placement) and correlation ratio (salary).")

    tbl = pd.DataFrame({
        "Factor (Original Code/Attribute Name)": factors["display_name"],
        "Type": factors["type"].str.capitalize(),
        "Placement Link": factors["placement_meaning"],
        "Placement Score (0–1)": factors["placement_strength"],
    })
    if has_sal:
        tbl["Salary Link"] = factors["salary_meaning"]
        tbl["Salary Score (0–1)"] = factors["salary_strength"]
    with st.expander("View combined factor table", expanded=True):
        st.dataframe(tbl, width="stretch", hide_index=True)

    st.markdown('<div class="section-eyebrow">Factor Deep Dive</div>', unsafe_allow_html=True)
    st.markdown("#### Explore One Factor in Detail")
    pick = st.selectbox("Choose a factor to inspect", factors["factor"].tolist(), format_func=label)
    grp, _ = core.group_summary(con, pick, kind_of[pick], salary)
    pick_strength = float(factors.loc[factors["factor"] == pick, "placement_strength"].iloc[0])
    render_insight_card(
        f"Takeaway — {label(pick)}",
        core.explain_factor_insight(con, pick, kind_of[pick], pick_strength, salary, descriptions=descriptions),
        tone="apricot",
    )

    grp_display = grp.copy()
    if kind_of[pick] == "categorical":
        grp_display["grp_label"] = grp_display["grp"].map(lambda v: core.format_value(pick, v))
    else:
        grp_display["grp_label"] = grp_display["grp"]

    a, b = st.columns(2)
    fig = px.bar(grp_display, x="grp_label", y="placement_rate", text="placement_rate",
                 hover_data=["students", "placed"], color_discrete_sequence=[NAVY],
                 title=f"Placement Rate (%) — {core.friendly_name(pick, descriptions)}")
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
    a.plotly_chart(style(fig, 350, has_legend=False).update_layout(
        xaxis_title=label(pick), yaxis_title="Placed (%)", yaxis_range=[0, 114]), width="stretch")

    if kind_of[pick] == "numeric":
        fig = px.box(view, x="outcome", y=pick, color="outcome", points="outliers",
                     category_orders={"outcome": [PLACED, NOT_PLACED]},
                     color_discrete_map={PLACED: NAVY, NOT_PLACED: TAUPE},
                     title=f"{core.friendly_name(pick, descriptions)} Distribution by Outcome")
        b.plotly_chart(style(fig, 350, has_legend=False).update_layout(
            showlegend=False, xaxis_title=None, yaxis_title=label(pick)), width="stretch")
    elif salary and "avg_salary" in grp_display and grp_display["avg_salary"].notna().any():
        fig = px.bar(grp_display, x="grp_label", y="avg_salary", color_discrete_sequence=[APRICOT],
                     title=f"Average Salary — {core.friendly_name(pick, descriptions)}")
        b.plotly_chart(style(fig, 350, has_legend=False).update_layout(
            xaxis_title=label(pick), yaxis_title="Average Salary"), width="stretch")
    else:
        b.dataframe(grp_display.drop(columns=["grp"]).rename(columns={"grp_label": "Group"}),
                    width="stretch", hide_index=True)
    if kind_of[pick] == "numeric" and salary:
        st.dataframe(grp_display.drop(columns=["grp_label"]).rename(columns={"grp": "Score Quarter"}),
                     width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# Reports (Background SQLite DBMS)
# --------------------------------------------------------------------------- #
with tab_rep:
    st.markdown('<div class="section-eyebrow">Database-Powered Reports</div>', unsafe_allow_html=True)
    st.markdown("#### Choose a Question to Answer")
    st.write("Select any report below.")

    reports = core.available_reports(df, numeric, categorical, salary, descriptions=descriptions)
    report_titles = {r["id"]: r["title"] for r in reports}
    chosen_id = st.selectbox("Select an analytical report", list(report_titles.keys()),
                             format_func=lambda rid: report_titles[rid])
    selected_report = next(r for r in reports if r["id"] == chosen_id)
    st.caption(f"Question answered: *{selected_report['question']}*")

    if st.button("Generate Report", type="primary") or f"rep_ran_{sig}_{chosen_id}" not in st.session_state:
        st.session_state[f"rep_ran_{sig}_{chosen_id}"] = True

    if st.session_state.get(f"rep_ran_{sig}_{chosen_id}"):
        try:
            out, ms, executed_sql, takeaway = core.run_report(con, selected_report)
            render_insight_card("Report Summary", takeaway, tone="navy")

            pretty_out = out.rename(columns=lambda c: c.replace("_", " ").title())
            st.dataframe(pretty_out, width="stretch", hide_index=True)

            dl_col, info_col = st.columns([1, 3])
            dl_col.download_button("Download Report (CSV)", out.to_csv(index=False),
                                   f"{selected_report['id']}.csv", mime="text/csv")
            info_col.caption(f"{len(out):,} row(s) returned from SQLite DBMS in {ms:.1f} ms")

            show_sql = st.checkbox("To inspect background SQL query & DBMS details",
                                   value=False, key=f"show_sql_{sig}")
            if show_sql:
                st.caption(f"Source script: `{selected_report['sql_file']}` · Table: `{core.TABLE}` (read-only mode)")
                st.code(executed_sql, language="sql")
                with st.expander("Database table schema & custom read-only query"):
                    schema = pd.read_sql_query(f"PRAGMA table_info({core.TABLE})", con)[["name", "type"]]
                    st.dataframe(schema, width="stretch", hide_index=True)
                    custom_sql = st.text_area("Run a custom read-only SELECT query", executed_sql,
                                              height=160, key=f"custom_sql_{chosen_id}_{sig}")
                    if st.button("Run custom query"):
                        try:
                            c_out, c_ms = core.run_sql(con, custom_sql)
                            st.caption(f"{len(c_out):,} row(s) in {c_ms:.1f} ms")
                            st.dataframe(c_out, width="stretch", hide_index=True)
                        except Exception as e:
                            st.error(f"Query failed: {e}")
        except Exception as e:
            st.error(f"Could not generate report: {e}")

# --------------------------------------------------------------------------- #
# Prediction Model
# --------------------------------------------------------------------------- #
X = core.model_frame(df, numeric, categorical)
with tab_model:
    try:
        with st.spinner("Training placement prediction models..."):
            clf = fit_classifier(X, df[core.TARGET], tuple(numeric), tuple(categorical), descriptions)
    except ValueError as e:
        clf = None
        st.warning(str(e))

    if clf:
        res = clf["results"]
        best = res[res["model"] == clf["best"]].iloc[0]
        m = st.columns(4)
        m[0].metric("Top Performing Model", clf["best"])
        m[1].metric("Test Accuracy", f"{best['test_accuracy'] * 100:.1f}%")
        m[2].metric("Cross-Validated Accuracy", f"{best['cv_accuracy'] * 100:.1f}%",
                    f"± {best['cv_std'] * 100:.1f}%", delta_color="off")
        m[3].metric("Baseline", f"{clf['baseline_accuracy'] * 100:.1f}%")

        plain = core.explain_classifier_for_stakeholders(clf, descriptions=descriptions)
        st.markdown('<div class="section-eyebrow">Model Interpretation</div>', unsafe_allow_html=True)
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            render_framed_card("Overall Reliability", plain["headline"], frame="frame-navy")
        with fc2:
            render_framed_card("Real-Student Results", plain["confusion_plain"], frame="frame-apricot")
        with fc3:
            render_framed_card("Ranking & Key Signals",
                               f"{plain['ranking_plain']} {plain['drivers_plain']}", frame="frame-taupe")

        st.markdown('<div class="section-eyebrow" style="margin-top:1.1rem;">Technical Evaluation</div>',
                    unsafe_allow_html=True)
        st.markdown("#### Model Comparison")
        st.caption(f"Split into {clf['n_train']} training and {clf['n_test']} held-out test students using 5-fold cross-validation.")
        st.dataframe(res.rename(columns=lambda c: c.replace("_", " ").title()), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        long = res.melt(id_vars="model", value_vars=["cv_accuracy", "test_accuracy", "test_roc_auc"],
                        var_name="metric", value_name="score")
        long["metric"] = long["metric"].map({
            "cv_accuracy": "CV accuracy",
            "test_accuracy": "Test accuracy",
            "test_roc_auc": "Test ROC-AUC",
        })
        fig = px.bar(long, x="model", y="score", color="metric", barmode="group",
                     color_discrete_sequence=[NAVY, APRICOT, TAUPE], title="Validation Scores by Model")
        c1.plotly_chart(style(fig, 360, has_legend=True).update_layout(xaxis_title=None, yaxis_title="Score (0 to 1)",
                                                                       yaxis_range=[0, 1.08]),
                        width="stretch")

        cm = clf["confusion"]
        fig = px.imshow(cm, text_auto=True, x=[NOT_PLACED, PLACED], y=[NOT_PLACED, PLACED],
                        color_continuous_scale=[ALABASTER, NAVY], title=f"Prediction Accuracy Matrix ({clf['best']})")
        c2.plotly_chart(style(fig, 360, has_legend=False).update_layout(xaxis_title="Predicted Outcome",
                                                                         yaxis_title="Actual Outcome",
                                                                         coloraxis_showscale=False),
                        width="stretch")

        c3, c4 = st.columns(2)
        imp = clf["importance"].head(12).sort_values("importance")
        fig = px.bar(imp, x="importance", y="display_name", orientation="h", error_x="std",
                     color_discrete_sequence=[NAVY], title="Which Factors the Model Relies On Most")
        c3.plotly_chart(style(fig, 360, has_legend=False).update_layout(
            xaxis_title="Drop in ROC-AUC when shuffled", yaxis_title=None), width="stretch")

        roc = clf["roc"]
        fig = go.Figure([
            go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=NAVY, width=3),
                       name=f"{clf['best']} Model"),
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=TAUPE, dash="dash"),
                       name="Random Guess (50/50)"),
        ])
        fig.update_layout(title="ROC Curve (Separation Quality)", xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
        c4.plotly_chart(style(fig, 360, has_legend=True), width="stretch")

    sal_model = None
    if salary:
        st.markdown('<div class="section-eyebrow">Compensation Estimation</div>', unsafe_allow_html=True)
        st.markdown("#### Salary Model (Placed Students)")
        try:
            with st.spinner("Training salary prediction model..."):
                sal_model = fit_salary(X, df[salary], tuple(numeric), tuple(categorical))
            render_insight_card("What the Salary Model Tells Us",
                                core.explain_salary_for_stakeholders(sal_model), tone="apricot")
            st.dataframe(sal_model["results"].rename(columns={"model": "Model", "r2": "R²", "mae": "Mean Abs. Error"}),
                         width="stretch", hide_index=True)
            st.caption(f"5-fold cross-validation on {sal_model['n']} placed students. "
                       f"Baseline error if guessing median salary for everyone: {sal_model['baseline_mae']:,.0f}.")
        except ValueError as e:
            st.info(str(e))

# --------------------------------------------------------------------------- #
# Predict a Student
# --------------------------------------------------------------------------- #
with tab_pred:
    if not clf:
        st.info("Train a model first (see the Prediction Model tab).")
    else:
        st.markdown('<div class="section-eyebrow">Individual Scenario Simulator</div>', unsafe_allow_html=True)
        st.markdown("#### Estimate a Student's Placement Outlook")
        st.write("Adjust a student's academic scores and background below. Values start at the typical student in your dataset.")
        with st.form("predict"):
            grid = st.columns(3)
            entry = {}
            for i, c in enumerate(chosen):
                with grid[i % 3]:
                    if c in numeric:
                        s = df[c].dropna()
                        entry[c] = st.number_input(label(c), float(s.min()), float(s.max()), float(s.median()))
                    else:
                        opts = sorted(df[c].dropna().astype(str).unique())
                        mode = df[c].dropna().astype(str).mode().iloc[0]
                        entry[c] = st.selectbox(label(c), opts, index=opts.index(mode),
                                                format_func=lambda v, col=c: core.format_value(col, v))
            go_btn = st.form_submit_button("Estimate Outlook", type="primary")
        if go_btn:
            row = pd.DataFrame([entry])[numeric + categorical]
            p = float(clf["final_model"].predict_proba(row)[0, 1])
            r1, r2 = st.columns(2)
            r1.metric("Estimated Chance of Placement", f"{p * 100:.0f}%")
            r1.progress(min(max(p, 0.0), 1.0))
            outlook = "Strong placement outlook." if p >= 0.7 else ("Moderately likely to be placed." if p >= 0.5 else "Needs targeted preparation / support.")
            r1.caption(outlook)
            if sal_model:
                est = float(sal_model["final_model"].predict(row)[0])
                mae = float(sal_model["results"].set_index("model").loc[sal_model["best"], "mae"])
                r2.metric("Expected Salary If Placed", f"{est:,.0f}")
                r2.caption(f"Typical estimate range: ±{mae:,.0f} based on past placed graduates.")

            notes = core.explain_student_prediction(entry, df, numeric, categorical, p, descriptions=descriptions)
            render_insight_card("Why the Model Gave This Estimate", notes, tone="navy")
            st.caption("Note: This is a statistical estimate based on historical student records, not a guarantee.")
