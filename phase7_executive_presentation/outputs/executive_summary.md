# Executive Business Presentation
## Hospital Operations & Revenue Risk Intelligence Platform

### 1. The business problem
Our multi-specialty, multi-city network loses revenue to insurance claim rejections and delayed payments, with limited predictive visibility into operational and financial risk. Data is fragmented across patient, visit and billing systems.

### 2. What we built (end-to-end platform)
A single pipeline — SQL analytics → EDA/feature engineering → ML models → evaluation/explainability → API deployment → monitoring/governance. See `system_architecture.png`.

### 3. Key insights (SQL + EDA)
- **₹135M of ₹522M billed (~26%) is not realised.**
  - **₹74.9M** lost to outright **rejections**.
  - **₹42.8M** tied up in **pending** claims (recoverable with faster collections).
- Rejection (~15%) and realization (~74%) are **uniform** across insurers and departments (highest rejection: SecureLife at 15.69%). EDA shows the *drivers* of rejection are **not captured** by current fields — a data-collection gap, not a model gap.

### 4. Model performance — in business terms
- **Model B (Claim Outcome)** flags **~72% of claims that would be Rejected** *before submission*, letting finance pre-screen them — vs a majority-class baseline that would catch 0%.
- **Model A (Visit Risk)** prioritises High-risk visits for resource planning; used only at aggregate level pending fairness improvements (Phase 4).
- We report these **honestly**: overall accuracy is near baseline because the current data has weak signal. The win is *targeted triage + calibrated probabilities*, not a headline number.

### 5. Financial impact (conservative scenario)
| lever                  |   addressable_inr |   assumed_capture_rate |   annual_uplift_inr |
|:-----------------------|------------------:|-----------------------:|--------------------:|
| Pending claims at risk |       4.28111e+07 |                   0.3  |         1.28433e+07 |
| Rejected claims (lost) |       7.48869e+07 |                   0.15 |         1.1233e+07  |

**Estimated annual revenue uplift ≈ ₹24.1M** under stated, deliberately conservative capture rates (30% of pending recovered, 15% of rejections prevented via pre-submission scrubbing). Upside grows materially once denial-reason and prior-auth fields are captured and the models retrained.

### 6. Deployment, scaling & risk strategy
- **Deployment:** FastAPI service (Phase 5) with schema validation and versioned prediction logs; integrates into finance dashboards and EHR workflows.
- **Scaling:** stateless API → horizontal scaling; SQL layer → warehouse; rolling-window retraining as volume grows.
- **Risk & governance (Phase 6):** data validation, PSI drift monitoring, audit logs, fairness review, and a documented retraining playbook. Models are **decision-support with a human in the loop**, never autonomous gates on care or payment.

### 7. The ask
1. Approve a 90-day pilot of Model B pre-submission scrubbing with the finance team.
2. Fund capture of **denial reason codes, prior-auth status and coding completeness** — the single highest-ROI step to lift model signal.
3. Stand up the monitoring/governance process for safe, compliant scaling.