# Phase 2 - EDA Summary & Key Insights

## Targets
- Visit risk: Low 49.9%, Medium 30.0%, High 20.1%
- Claim status: Paid 59.8%, Pending 25.1%, Rejected 15.2%

## Financial picture
- Total billed: ₹521,768,936
- Total approved: ₹387,155,888
- Total revenue leakage: ₹134,613,048 (25.8% of billed)

## Signal strength (CRITICAL FINDING)
- Strongest feature→**risk** association: **0.034**
- Strongest feature→**claim** association: **0.050**

Both are far below the ~0.1 threshold normally considered even a *weak* association. In plain terms: **the recorded features carry almost no predictive signal for either target** in this dataset. This is the single most important EDA insight and it sets realistic expectations for Phase 3/4 - models will land near the majority-class baseline, and the business value lies in the *platform, calibration and the data-collection recommendation*, not in headline accuracy. See `target_signal_strength.csv`.

## Engineered features
`prior_visits`, `is_returning_patient`, `days_since_registration`, `age_band`, `los_band`, `billed_band`, `visit_month`, `visit_dayofweek`, `is_weekend`, `above_dept_median_cost` - all computed leakage-safe (patient history uses strictly prior visits).

Curated output: `outputs/master_features.csv` (feeds Phase 3+).