-- =====================================================================
-- Phase 1 - SQL Analytics Layer
-- Relational schema with integrity constraints for the hospital network.
--
-- Design goals:
--   * Enforce primary keys, foreign keys and domain CHECK constraints so the
--     analytics layer can be trusted by every downstream phase.
--   * Type dates as TEXT in ISO-8601 (YYYY-MM-DD) so SQLite date() functions work.
--   * Add indexes on the columns used by the joins / filters in views.sql.
-- =====================================================================

PRAGMA foreign_keys = ON;

DROP VIEW  IF EXISTS v_department_performance;
DROP VIEW  IF EXISTS v_patient_flow_efficiency;
DROP VIEW  IF EXISTS v_insurance_provider_behavior;
DROP VIEW  IF EXISTS v_revenue_realization;
DROP VIEW  IF EXISTS v_monthly_revenue_trend;
DROP VIEW  IF EXISTS v_high_risk_revenue_exposure;
DROP VIEW  IF EXISTS v_visit_billing_master;

DROP TABLE IF EXISTS billing;
DROP TABLE IF EXISTS visits;
DROP TABLE IF EXISTS patients;

-- ---------------------------------------------------------------------
-- patients : one row per registered patient
-- ---------------------------------------------------------------------
CREATE TABLE patients (
    patient_id          INTEGER PRIMARY KEY,
    age                 INTEGER NOT NULL CHECK (age BETWEEN 0 AND 120),
    gender              TEXT    NOT NULL CHECK (gender IN ('M', 'F')),
    city                TEXT    NOT NULL,
    insurance_provider  TEXT    NOT NULL,
    chronic_flag        INTEGER NOT NULL CHECK (chronic_flag IN (0, 1)),
    registration_date   TEXT    NOT NULL
);

-- ---------------------------------------------------------------------
-- visits : one row per hospital visit (operational fact table)
-- ---------------------------------------------------------------------
CREATE TABLE visits (
    visit_id              INTEGER PRIMARY KEY,
    patient_id            INTEGER NOT NULL,
    visit_date            TEXT    NOT NULL,
    department            TEXT    NOT NULL,
    visit_type            TEXT    NOT NULL CHECK (visit_type IN ('ER', 'OPD', 'ICU')),
    length_of_stay_hours  REAL    NOT NULL CHECK (length_of_stay_hours >= 0),
    risk_score            TEXT    NOT NULL CHECK (risk_score IN ('Low', 'Medium', 'High')),
    doctor_id             INTEGER NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients (patient_id)
);

-- ---------------------------------------------------------------------
-- billing : one row per claim/invoice (financial fact table)
--   approved_amount and payment_days are realised only AFTER adjudication,
--   so they are nullable (pending / not-yet-paid claims).
-- ---------------------------------------------------------------------
CREATE TABLE billing (
    bill_id          INTEGER PRIMARY KEY,
    visit_id         INTEGER NOT NULL,
    billed_amount    REAL    NOT NULL CHECK (billed_amount >= 0),
    approved_amount  REAL             CHECK (approved_amount IS NULL OR approved_amount >= 0),
    claim_status     TEXT    NOT NULL CHECK (claim_status IN ('Paid', 'Pending', 'Rejected')),
    payment_days     REAL             CHECK (payment_days IS NULL OR payment_days >= 0),
    billing_date     TEXT    NOT NULL,
    FOREIGN KEY (visit_id) REFERENCES visits (visit_id)
);

-- ---------------------------------------------------------------------
-- Indexes : speed up the joins and group-bys used across the views
-- ---------------------------------------------------------------------
CREATE INDEX idx_visits_patient        ON visits  (patient_id);
CREATE INDEX idx_visits_department     ON visits  (department);
CREATE INDEX idx_visits_date           ON visits  (visit_date);
CREATE INDEX idx_visits_risk           ON visits  (risk_score);
CREATE INDEX idx_billing_visit         ON billing (visit_id);
CREATE INDEX idx_billing_status        ON billing (claim_status);
CREATE INDEX idx_billing_date          ON billing (billing_date);
CREATE INDEX idx_patients_provider     ON patients (insurance_provider);
CREATE INDEX idx_patients_city         ON patients (city);
