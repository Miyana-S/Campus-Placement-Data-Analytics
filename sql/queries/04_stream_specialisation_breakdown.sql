-- Placement & salary breakdown across 12th stream, undergrad field, and MBA specialisation
SELECT
    hsc_s AS high_school_stream,
    degree_t AS undergrad_field,
    specialisation AS mba_specialisation,
    COUNT(*) AS students,
    SUM(is_placed) AS placed_students,
    ROUND(100.0 * SUM(is_placed) / COUNT(*), 1) AS placement_rate_pct,
    ROUND(AVG(salary), 0) AS average_salary
FROM students
GROUP BY hsc_s, degree_t, specialisation
HAVING COUNT(*) >= 3
ORDER BY placement_rate_pct DESC, students DESC;
