-- Placement rate and salary comparison by prior work experience
SELECT
    workex AS work_experience,
    COUNT(*) AS students,
    SUM(is_placed) AS placed_students,
    ROUND(100.0 * SUM(is_placed) / COUNT(*), 1) AS placement_rate_pct,
    ROUND(AVG(salary), 0) AS average_salary
FROM students
WHERE workex IS NOT NULL
GROUP BY workex
ORDER BY placement_rate_pct DESC;
