-- =====================================================================
-- Phase 1 - Ad-hoc business analyses (run on top of the views)
-- Each query is tagged with a -- @name: marker; build_database.py splits on
-- these markers and exports every result set to outputs/<name>.csv.
-- =====================================================================

-- @name: department_performance
SELECT * FROM v_department_performance;

-- @name: patient_flow_efficiency
SELECT * FROM v_patient_flow_efficiency;

-- @name: insurance_provider_behavior
SELECT * FROM v_insurance_provider_behavior;

-- @name: revenue_realization
SELECT * FROM v_revenue_realization;

-- @name: monthly_revenue_trend
SELECT * FROM v_monthly_revenue_trend;

-- @name: high_risk_revenue_exposure
SELECT * FROM v_high_risk_revenue_exposure LIMIT 25;

-- @name: top_doctors_by_volume
-- Operational load per doctor: who is carrying the most (and riskiest) volume?
SELECT
    doctor_id,
    department,
    COUNT(*)                                              AS visits,
    SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END)  AS high_risk_visits,
    ROUND(AVG(length_of_stay_hours), 2)                   AS avg_los_hours
FROM v_visit_billing_master
GROUP BY doctor_id, department
ORDER BY visits DESC
LIMIT 20;

-- @name: city_revenue_leakage
-- Which cities leak the most revenue (billed but never approved)?
SELECT
    city,
    COUNT(*)                                AS claims,
    ROUND(SUM(billed_amount), 2)            AS total_billed,
    ROUND(SUM(revenue_leakage), 2)          AS total_revenue_leakage,
    ROUND(100.0 * SUM(revenue_leakage) / NULLIF(SUM(billed_amount), 0), 2)
                                            AS leakage_pct
FROM v_visit_billing_master
WHERE bill_id IS NOT NULL
GROUP BY city
ORDER BY total_revenue_leakage DESC;

-- @name: chronic_vs_acute_risk
-- Do chronic patients present at higher operational risk?
SELECT
    CASE WHEN chronic_flag = 1 THEN 'Chronic' ELSE 'Non-chronic' END AS patient_group,
    COUNT(*)                                                         AS visits,
    SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END)             AS high_risk_visits,
    ROUND(100.0 * SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END) / COUNT(*), 2)
                                                                    AS high_risk_pct,
    ROUND(AVG(length_of_stay_hours), 2)                             AS avg_los_hours
FROM v_visit_billing_master
GROUP BY patient_group;

-- @name: data_quality_summary
-- A SQL-side data-quality probe: nullability and orphan checks.
SELECT
    (SELECT COUNT(*) FROM billing WHERE approved_amount IS NULL) AS billing_null_approved,
    (SELECT COUNT(*) FROM billing WHERE payment_days  IS NULL)   AS billing_null_payment_days,
    (SELECT COUNT(*) FROM visits  WHERE patient_id NOT IN (SELECT patient_id FROM patients))
                                                                 AS visits_orphaned,
    (SELECT COUNT(*) FROM billing WHERE visit_id   NOT IN (SELECT visit_id FROM visits))
                                                                 AS billing_orphaned,
    (SELECT COUNT(*) FROM visits) - (SELECT COUNT(*) FROM billing) AS visits_without_billing;
