-- Group breakdown for any categorical factor
SELECT CAST({col} AS TEXT) AS grp,
       COUNT(*) AS students,
       SUM({target}) AS placed,
       ROUND(100.0 * SUM({target}) / COUNT(*), 1) AS placement_rate{sal_out}
FROM {table}
WHERE {col} IS NOT NULL
GROUP BY {col}
ORDER BY placement_rate DESC;
