-- Quartile breakdown for any numeric factor using SQLite window function NTILE(4)
WITH ranked AS (
  SELECT {target} {sal_in}, {col} AS v,
         NTILE(4) OVER (ORDER BY {col}) AS quartile
  FROM {table}
  WHERE {col} IS NOT NULL
)
SELECT 'Q' || quartile || ' (' || ROUND(MIN(v), 1) || ' to ' || ROUND(MAX(v), 1) || ')' AS grp,
       COUNT(*) AS students,
       SUM({target}) AS placed,
       ROUND(100.0 * SUM({target}) / COUNT(*), 1) AS placement_rate{sal_out}
FROM ranked
GROUP BY quartile
ORDER BY quartile;
