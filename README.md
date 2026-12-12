# Campus Placement Data Analytics

> **Live Interactive Dashboard:** Replace `YOUR_STREAMLIT_APP_URL` below with your deployed link from Streamlit Community Cloud so anyone can launch the app in one click:
>
> [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](YOUR_STREAMLIT_APP_URL)

Find out which factors (academic scores, work experience, specialisation, and so on) relate most to **placement** and **salary**, explore the data with background **SQL** reports, translate cryptic column codes automatically using a **local LLM** (or built-in data profiler), and estimate a student's chances with a **prediction model**. All of it runs in one interactive Streamlit dashboard.

The project is built on the [Campus Recruitment dataset](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement) by Ben Roshan (Kaggle), but it is not tied to it: **upload any student table and the app adapts to the columns it finds.**

**Topics:** DBMS (SQLite, SQL analysis) and Machine Learning (scikit-learn)

## What it does

| Area | Details |
|---|---|
| Overview | Placement rate, salary summary, plain-English stakeholder brief, "Which is Which" column dictionary, and glossary of technical terms |
| Factors & Drivers | Ranks every factor with both statistical strength and plain-English driver meaning; drill into any factor with clean charts |
| Reports (Database) | Pre-built analytical questions executed silently in the background via SQLite & `sql/` scripts; optional reviewer toggle to inspect SQL |
| Prediction Model | Compares Logistic Regression, Random Forest and Gradient Boosting with both stakeholder summaries and full technical metrics + salary model |
| Predict a Student | Interactive student simulator with placement probability, expected salary, and plain-English explanation of key strengths/watch areas |

## Deploy on Streamlit Community Cloud (Free)

So visitors can click the link at the top of this README and use the dashboard immediately:

1. Push your latest commits to GitHub (`main` branch).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
3. Select repository `Miyana-S/Campus-Placement-Data-Analysis`, branch `main`, and main file path `app.py`, then click **Deploy**.
4. Copy the generated `https://...streamlit.app` URL and replace `YOUR_STREAMLIT_APP_URL` at the top of `README.md`.

> **Note on Local LLM:** When running locally with [Ollama](https://ollama.com/) active (`http://localhost:11434`), the app automatically uses your local LLM to interpret column abbreviations. When deployed on Streamlit Community Cloud (where no local Ollama daemon runs), it automatically uses the built-in data-driven semantic profiler and starts directly with interactive demo data (or any uploaded CSV/Excel file).

## Run it locally

```bash
git clone https://github.com/Miyana-S/Campus-Placement-Data-Analysis.git
cd Campus-Placement-Data-Analysis
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dataset file `Placement_Data_Full_Class.csv` goes in the `data/` folder. If it is missing, the sidebar still offers file upload and a synthetic demo dataset.

## Using your own dataset

Choose **Upload my own file** in the sidebar (CSV or Excel, one row per student). The app then:

1. Cleans column names and converts numeric-looking text into numbers.
2. Guesses the placement-status column, the "placed" value and the salary column from their names. You can change any guess in the sidebar.
3. If there is no status column, treats "has a salary" as placed.
4. Skips ID columns, constant columns, mostly-empty columns and text columns with more than 30 distinct values.
5. Treats numbers with more than 6 distinct values as numeric, and everything else as categories.
6. Handles missing values, so you do not need to clean the file first.

Tip: remove any factor in the sidebar that is only known *after* placement (for example, the company name), otherwise the model gets the answer.

## Design

```mermaid
flowchart LR
    A[CSV / Excel upload<br/>or Kaggle file] --> B[prepare<br/>clean + detect columns]
    B --> C[(SQLite table<br/>students)]
    B --> D[Factor ranking<br/>Cramér's V, correlation, correlation ratio]
    B --> E[ML pipeline<br/>impute, scale, one-hot]
    C --> F[SQL group analysis<br/>quartiles, placement rate, avg salary]
    E --> G[3 classifiers + salary regressors]
    D --> H[Streamlit dashboard]
    F --> H
    G --> H
```

**Database schema.** A single table keeps things simple and fast for a dataset this size:

```
students(<one column per column in the file>, is_placed INTEGER)   -- is_placed: 1 = placed, 0 = not placed
```

For the Kaggle file the columns are `sl_no, gender, ssc_p, ssc_b, hsc_p, hsc_b, hsc_s, degree_p, degree_t, workex, etest_p, specialisation, mba_p, status, salary`, plus `is_placed`. Numeric factors are split into quartiles with the window function `NTILE(4)`, then grouped to get placement rate and average salary per quartile. See the "SQL behind this view" panel in the app for the exact query.

**Choices made**

- *Factor strength* is a number from 0 to 1, so numeric and categorical factors can sit on one chart: correlation for numeric factors, Cramér's V for categorical factors vs placement, and correlation ratio for categorical factors vs salary.
- *Model selection* uses 5-fold cross-validation on a training split (80%). Final scores come from a test split (20%) the models have not seen. The chosen model is refitted on all rows for the prediction form.
- *Salary* is modelled on log scale so a few very high salaries do not dominate.
- *Salary is never used as an input* to the placement model, because only placed students have one.

## Project structure

```
app.py              Streamlit dashboard (warm cream UI + stakeholder briefs)
core.py             Data cleaning, SQLite runner, column dictionary, plain-English translator, ML models
test_core.py        Automated tests (pytest)
sql/                SQL DBMS layer for reviewers & runtime execution
  ├── README.md     DBMS architecture & query documentation
  ├── schema.sql    students table DDL and analytical views
  ├── queries/      Standalone SQLite queries (CTEs, window functions, aggregations)
  └── templates/    Parameterized SQL templates for arbitrary uploaded datasets
requirements.txt    Dependencies
data/               Puts Placement_Data_Full_Class.csv or dataset here
.streamlit/         Warm cream theme settings
```

## Testing

```bash
pytest -q
```

Tests check column detection, ID-column removal, that SQL results match pandas, that the SQL layer is read-only, that the model is at least as good as guessing the majority, and that datasets without a status column still work.


## Limitations

- The Kaggle dataset has only 215 students, so accuracy numbers have a wide margin of error. Re-running with a different random seed can move test accuracy by a few points.
- The closest equivalents of CGPA, internship or skills are degree percentage, work experience (`workex`) and degree type (`degree_t`).
- The app shows *associations*, not causes.

## Credits

Dataset: *Campus Recruitment* by Ben Roshan, Kaggle (https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement). 
