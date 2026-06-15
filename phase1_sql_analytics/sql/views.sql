-- =====================================================================
-- Phase 1 - Reusable business views (the "BI foundation")
--
-- These views are the single source of truth that hospital leadership,
-- clinical teams and finance use, and that every later phase reads from.
-- Each view answers a recurring business question.
-- =====================================================================

-- ---------------------------------------------------------------------
-- v_visit_billing_master
-- Fully denormalised grain = one row per visit joined to its patient and
-- (left-joined) billing record. This is the workhorse other views build on.
-- LEFT JOIN on billing so visits without a bill are not silently dropped.
-- ---------------------------------------------------------------------
CREATE VIEW v_visit_billing_master AS
SELECT
    v.visit_id,
    v.visit_date,
    v.department,
    v.visit_type,
    v.length_of_stay_hours,
    v.risk_score,
    v.doctor_id,
    p.patient_id,
    p.age,
    p.gender,
    p.city,
    p.insurance_provider,
    p.chronic_flag,
    b.bill_id,
    b.billed_amount,
    b.approved_amount,
    b.claim_status,
    b.payment_days,
    b.billing_date,
    -- Revenue leakage = amount billed but not approved (NULL approved treated as 0)
    (b.billed_amount - COALESCE(b.approved_amount, 0)) AS revenue_leakage
FROM visits v
JOIN patients p ON v.patient_id = p.patient_id
LEFT JOIN billing b ON v.visit_id = b.visit_id;

-- ---------------------------------------------------------------------
-- v_department_performance
-- How is each clinical department performing on volume, acuity, stay and money?
-- ---------------------------------------------------------------------
CREATE VIEW v_department_performance AS
SELECT
    department,
    COUNT(*)                                                   AS total_visits,
    ROUND(AVG(length_of_stay_hours), 2)                        AS avg_length_of_stay_hours,
    SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END)       AS high_risk_visits,
    ROUND(100.0 * SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END) / COUNT(*), 2)
                                                               AS high_risk_pct,
    ROUND(SUM(billed_amount), 2)                               AS total_billed,
    ROUND(SUM(COALESCE(approved_amount, 0)), 2)                AS total_approved,
    ROUND(SUM(revenue_leakage), 2)                             AS total_revenue_leakage,
    ROUND(100.0 * SUM(COALESCE(approved_amount, 0)) / NULLIF(SUM(billed_amount), 0), 2)
                                                               AS revenue_realization_pct
FROM v_visit_billing_master
GROUP BY department
ORDER BY total_billed DESC;

-- ---------------------------------------------------------------------
-- v_patient_flow_efficiency
-- Patient flow by visit type and month: throughput and length-of-stay.
-- ---------------------------------------------------------------------
CREATE VIEW v_patient_flow_efficiency AS
SELECT
    strftime('%Y-%m', visit_date)                AS visit_month,
    visit_type,
    COUNT(*)                                     AS visits,
    ROUND(AVG(length_of_stay_hours), 2)          AS avg_length_of_stay_hours,
    ROUND(MAX(length_of_stay_hours), 2)          AS max_length_of_stay_hours,
    SUM(CASE WHEN risk_score = 'High' THEN 1 ELSE 0 END) AS high_risk_visits
FROM v_visit_billing_master
GROUP BY visit_month, visit_type
ORDER BY visit_month, visit_type;

-- ---------------------------------------------------------------------
-- v_insurance_provider_behavior
-- How does each insurer behave: approval rate, rejection rate, payment speed?
-- This is the core "revenue risk" lens on the payer side.
-- ---------------------------------------------------------------------
CREATE VIEW v_insurance_provider_behavior AS
SELECT
    insurance_provider,
    COUNT(*)                                                          AS total_claims,
    SUM(CASE WHEN claim_status = 'Paid'     THEN 1 ELSE 0 END)        AS paid_claims,
    SUM(CASE WHEN claim_status = 'Pending'  THEN 1 ELSE 0 END)        AS pending_claims,
    SUM(CASE WHEN claim_status = 'Rejected' THEN 1 ELSE 0 END)        AS rejected_claims,
    ROUND(100.0 * SUM(CASE WHEN claim_status = 'Rejected' THEN 1 ELSE 0 END) / COUNT(*), 2)
                                                                      AS rejection_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN claim_status = 'Paid' THEN 1 ELSE 0 END) / COUNT(*), 2)
                                                                      AS paid_rate_pct,
    ROUND(AVG(payment_days), 2)                                       AS avg_payment_days,
    ROUND(SUM(billed_amount), 2)                                      AS total_billed,
    ROUND(SUM(revenue_leakage), 2)                                    AS total_revenue_leakage
FROM v_visit_billing_master
WHERE bill_id IS NOT NULL
GROUP BY insurance_provider
ORDER BY rejection_rate_pct DESC;

-- ---------------------------------------------------------------------
-- v_revenue_realization
-- Top-line financial scorecard split by claim status.
-- ---------------------------------------------------------------------
CREATE VIEW v_revenue_realization AS
SELECT
    claim_status,
    COUNT(*)                                       AS claims,
    ROUND(SUM(billed_amount), 2)                    AS total_billed,
    ROUND(SUM(COALESCE(approved_amount, 0)), 2)     AS total_approved,
    ROUND(SUM(revenue_leakage), 2)                  AS total_revenue_leakage,
    ROUND(AVG(billed_amount), 2)                    AS avg_billed,
    ROUND(AVG(payment_days), 2)                     AS avg_payment_days
FROM v_visit_billing_master
WHERE bill_id IS NOT NULL
GROUP BY claim_status
ORDER BY total_billed DESC;

-- ---------------------------------------------------------------------
-- v_monthly_revenue_trend
-- Month-over-month billed vs approved and leakage - the finance trend line.
-- ---------------------------------------------------------------------
CREATE VIEW v_monthly_revenue_trend AS
SELECT
    strftime('%Y-%m', billing_date)               AS billing_month,
    COUNT(*)                                       AS claims,
    ROUND(SUM(billed_amount), 2)                    AS total_billed,
    ROUND(SUM(COALESCE(approved_amount, 0)), 2)     AS total_approved,
    ROUND(SUM(revenue_leakage), 2)                  AS total_revenue_leakage,
    ROUND(100.0 * SUM(COALESCE(approved_amount, 0)) / NULLIF(SUM(billed_amount), 0), 2)
                                                   AS revenue_realization_pct
FROM v_visit_billing_master
WHERE bill_id IS NOT NULL
GROUP BY billing_month
ORDER BY billing_month;

-- ---------------------------------------------------------------------
-- v_high_risk_revenue_exposure
-- Where do clinical risk and financial risk overlap? High-risk visits whose
-- claims are not Paid are the priority watch-list for leadership.
-- ---------------------------------------------------------------------
CREATE VIEW v_high_risk_revenue_exposure AS
SELECT
    department,
    insurance_provider,
    COUNT(*)                                       AS high_risk_visits,
    SUM(CASE WHEN claim_status = 'Rejected' THEN 1 ELSE 0 END) AS high_risk_rejected,
    ROUND(SUM(CASE WHEN claim_status <> 'Paid' THEN revenue_leakage ELSE 0 END), 2)
                                                   AS at_risk_revenue
FROM v_visit_billing_master
WHERE risk_score = 'High' AND bill_id IS NOT NULL
GROUP BY department, insurance_provider
ORDER BY at_risk_revenue DESC;
