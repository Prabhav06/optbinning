SELECT a.id, a.month, a.debt_ratio, AVG(h.utilization) AS utilization,
       SUM(h.late) AS late_count, a.default_next_month
FROM applications a JOIN history h ON h.id = a.id
WHERE h.month >= a.month - 6 AND h.month < a.month
GROUP BY a.id, a.month, a.debt_ratio, a.default_next_month
HAVING COUNT(DISTINCT h.month) = 6
ORDER BY a.month, a.id
