-- Overall placement & compensation summary across all students
SELECT
    COUNT(*) AS total_students,
    SUM(is_placed) AS placed_students,
    COUNT(*) - SUM(is_placed) AS not_placed_students,
    ROUND(100.0 * AVG(is_placed), 1) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN is_placed = 1 THEN salary END), 0) AS average_salary,
    ROUND(MIN(CASE WHEN is_placed = 1 THEN salary END), 0) AS lowest_salary,
    ROUND(MAX(CASE WHEN is_placed = 1 THEN salary END), 0) AS highest_salary
FROM students;
