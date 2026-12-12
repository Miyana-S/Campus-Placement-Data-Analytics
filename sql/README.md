# SQL DBMS Layer (`sql/`)

This directory contains the relational database definitions, reusable query templates, and analytical SQL scripts used by the **Campus Placement Analytics** engine (`core.py`).

## Architecture

- **DBMS Engine:** SQLite (relational SQL engine initialized per dataset session with read-only query enforcement via `PRAGMA query_only = ON`).
- **Schema & Views (`schema.sql`):** Defines the `students` table, column semantics, and analytical views (`v_placed_students`, `v_placement_kpis`).
- **Analytical Queries (`queries/`):** Standalone SQL scripts using Common Table Expressions (`WITH`), window functions (`NTILE(4)`, `DENSE_RANK()`), conditional aggregation (`CASE WHEN`), subqueries, and `GROUP BY` / `HAVING` clauses.
- **Dynamic Templates (`templates/`):** Parameterized SQL templates used when a user uploads a custom CSV or Excel file with different column names.

## Query Index

| File | Purpose | Key SQL Features |
|---|---|---|
| `schema.sql` | Table DDL & KPI views | `CREATE TABLE`, `CREATE VIEW` |
| `queries/01_overall_summary.sql` | Cohort totals, placement rate, salary bounds | `COUNT`, `SUM`, `AVG`, `CASE WHEN` |
| `queries/02_work_experience_impact.sql` | Placement & salary by prior work experience | `GROUP BY`, `ROUND`, `ORDER BY` |
| `queries/03_academic_quartiles.sql` | 10th-grade score tiers vs placement rate | `WITH` CTE, `NTILE(4) OVER (...)` |
| `queries/04_stream_specialisation_breakdown.sql` | Cross-segment comparison across streams & majors | Multi-column `GROUP BY`, `HAVING` |
| `queries/05_top_compensation_profiles.sql` | Top 10 salary offers and student profiles | `DENSE_RANK() OVER (...)`, `LIMIT` |
| `queries/06_strong_candidates_unplaced.sql` | High-scoring students who missed placement | Correlated/scalar subqueries |
| `templates/group_numeric_quartiles.sql` | Dynamic quartile analysis for any numeric factor | `NTILE(4)` window function |
| `templates/group_categorical.sql` | Dynamic group summary for any categorical factor | `CAST`, `GROUP BY` |
