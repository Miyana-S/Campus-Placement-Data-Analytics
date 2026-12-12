-- High-potential unplaced students: above-average undergrad & 10th scores who were not placed
SELECT
    gender,
    ROUND(ssc_p, 1) AS grade_10_pct,
    ROUND(hsc_p, 1) AS grade_12_pct,
    ROUND(degree_p, 1) AS undergrad_pct,
    ROUND(mba_p, 1) AS mba_pct,
    ROUND(etest_p, 1) AS employability_test_pct,
    workex AS work_experience,
    specialisation AS mba_specialisation
FROM students
WHERE is_placed = 0
  AND degree_p >= (SELECT AVG(degree_p) FROM students WHERE is_placed = 1)
  AND ssc_p >= (SELECT AVG(ssc_p) FROM students WHERE is_placed = 1)
ORDER BY degree_p DESC, mba_p DESC;
