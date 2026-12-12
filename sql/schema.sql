-- ============================================================================
-- Campus Placement Analytics - SQLite DBMS Schema & Analytical Views
-- ============================================================================
-- This schema documents the `students` table created at runtime from the
-- Kaggle Campus Recruitment dataset (or any uploaded student CSV/Excel file).
-- Note: `is_placed` is a standardized binary indicator derived during ingestion
-- (1 = Placed, 0 = Not Placed).
-- ============================================================================

CREATE TABLE IF NOT EXISTS students (
    sl_no           INTEGER PRIMARY KEY,   -- Student serial / row identifier
    gender          TEXT,                  -- Student gender ('M', 'F')
    ssc_p           REAL,                  -- 10th Grade / Secondary School %
    ssc_b           TEXT,                  -- 10th Grade education board ('Central', 'Others')
    hsc_p           REAL,                  -- 12th Grade / Higher Secondary %
    hsc_b           TEXT,                  -- 12th Grade education board ('Central', 'Others')
    hsc_s           TEXT,                  -- 12th Grade stream ('Commerce', 'Science', 'Arts')
    degree_p        REAL,                  -- Undergraduate degree %
    degree_t        TEXT,                  -- Undergraduate field ('Comm&Mgmt', 'Sci&Tech', 'Others')
    workex          TEXT,                  -- Prior work / internship experience ('Yes', 'No')
    etest_p         REAL,                  -- Employability / aptitude test %
    specialisation  TEXT,                  -- MBA specialisation ('Mkt&Fin', 'Mkt&HR')
    mba_p           REAL,                  -- MBA aggregate %
    status          TEXT,                  -- Original placement status ('Placed', 'Not Placed')
    salary          REAL,                  -- Annual salary offer (NULL when not placed)
    is_placed       INTEGER NOT NULL       -- Derived placement flag (1 = Placed, 0 = Not Placed)
);

-- Reusable analytical view of placed students with valid compensation records
CREATE VIEW IF NOT EXISTS v_placed_students AS
SELECT *
FROM students
WHERE is_placed = 1;

-- Reusable summary view of overall placement KPIs
CREATE VIEW IF NOT EXISTS v_placement_kpis AS
SELECT
    COUNT(*) AS total_students,
    SUM(is_placed) AS placed_students,
    COUNT(*) - SUM(is_placed) AS not_placed_students,
    ROUND(100.0 * AVG(is_placed), 1) AS placement_rate_pct,
    ROUND(AVG(salary), 0) AS avg_salary,
    ROUND(MAX(salary), 0) AS max_salary
FROM students;
