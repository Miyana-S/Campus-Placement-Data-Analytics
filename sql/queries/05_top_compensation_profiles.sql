-- Top 10 compensation offers with candidate academic and experience profile
SELECT
    DENSE_RANK() OVER (ORDER BY salary DESC) AS salary_rank,
    gender,
    ROUND(ssc_p, 1) AS grade_10_pct,
    ROUND(hsc_p, 1) AS grade_12_pct,
    ROUND(degree_p, 1) AS undergrad_pct,
    ROUND(mba_p, 1) AS mba_pct,
    workex AS work_experience,
    specialisation AS mba_specialisation,
    ROUND(salary, 0) AS salary_offer
FROM students
WHERE is_placed = 1
  AND salary IS NOT NULL
ORDER BY salary DESC
LIMIT 10;
