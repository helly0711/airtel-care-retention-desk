-- name: churn_by_contract
SELECT
    contract,
    COUNT(*) AS subscribers,
    SUM(churned) AS churned_count,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(monthly_charges_inr), 2) AS avg_monthly_charges_inr,
    ROUND(AVG(tenure_months), 1) AS avg_tenure_months
FROM subscribers
GROUP BY contract
ORDER BY churn_rate_pct DESC;

-- name: churn_by_city
SELECT
    city,
    COUNT(*) AS subscribers,
    SUM(churned) AS churned_count,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    SUM(CASE WHEN churned = 1 THEN monthly_charges_inr ELSE 0 END) AS churned_mrr_inr
FROM subscribers
GROUP BY city
ORDER BY churn_rate_pct DESC;

-- name: ticket_sla_by_category_channel
SELECT
    category,
    channel,
    COUNT(*) AS ticket_count,
    SUM(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END) AS open_tickets,
    ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
    ROUND(100.0 * SUM(CASE WHEN priority = 'High' THEN 1 ELSE 0 END) / COUNT(*), 2) AS high_priority_pct
FROM tickets
GROUP BY category, channel
ORDER BY category, avg_resolution_hours DESC;

-- name: agent_before_after_summary
SELECT
    city,
    COUNT(*) AS agent_count,
    ROUND(AVG(hours_before), 2) AS avg_hours_before,
    ROUND(AVG(hours_after), 2) AS avg_hours_after,
    ROUND(AVG(hours_after - hours_before), 2) AS avg_delta_hours
FROM agents
GROUP BY city
ORDER BY avg_delta_hours ASC;

-- name: usage_vs_plan_cap
SELECT
    p.plan_id,
    p.plan_name,
    p.line,
    p.data_cap_gb,
    COUNT(DISTINCT s.subscriber_id) AS subscribers,
    ROUND(AVG(u.data_gb), 2) AS avg_monthly_gb,
    ROUND(100.0 * AVG(u.data_gb) / p.data_cap_gb, 2) AS avg_cap_utilization_pct
FROM plans p
LEFT JOIN subscribers s ON p.plan_id = s.plan_id
LEFT JOIN monthly_usage u ON s.subscriber_id = u.subscriber_id
GROUP BY p.plan_id, p.plan_name, p.line, p.data_cap_gb
ORDER BY p.plan_id;

-- name: top_at_risk_cities_by_tickets
SELECT
    s.city,
    COUNT(DISTINCT s.subscriber_id) AS total_subscribers,
    COUNT(t.ticket_id) AS total_tickets,
    ROUND(1.0 * COUNT(t.ticket_id) / COUNT(DISTINCT s.subscriber_id), 2) AS tickets_per_subscriber,
    ROUND(100.0 * AVG(s.churned), 2) AS churn_rate_pct
FROM subscribers s
LEFT JOIN tickets t ON s.subscriber_id = t.subscriber_id
GROUP BY s.city
ORDER BY tickets_per_subscriber DESC;
