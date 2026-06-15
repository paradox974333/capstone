# Phase 2 - Data Quality Report

- Rows analysed (visit grain): **25,000**
- Distinct patients: **4,967**

## Missing values
|                 |   missing_count |   missing_pct |
|:----------------|----------------:|--------------:|
| approved_amount |            1318 |          5.27 |
| payment_days    |             790 |          3.16 |

Interpretation: `approved_amount` and `payment_days` are missing for **pending / unpaid** claims. These are *structurally* missing (the event hasn't happened yet), not data-entry errors - and they are **post-outcome** fields that must be excluded from the claim-outcome model to avoid leakage.

## Outliers (IQR rule)
| column               |       q1 |       q3 |      iqr |   lower_fence |   upper_fence |   n_outliers |   pct_outliers |
|:---------------------|---------:|---------:|---------:|--------------:|--------------:|-------------:|---------------:|
| age                  |    33    |    57    |    24    |         -3    |         93    |            0 |           0    |
| length_of_stay_hours |     9.96 |    27.31 |    17.35 |        -16.07 |         53.34 |          256 |           1.02 |
| billed_amount        | 11582.5  | 28398.1  | 16815.6  |     -13641    |      53621.5  |          373 |           1.49 |
| approved_amount      |  4603.07 | 24845    | 20242    |     -25759.8  |      55207.9  |          250 |           1.06 |
| payment_days         |     8    |    17    |     9    |         -5.5  |         30.5  |          509 |           2.1  |

## Leakage contract
The following columns are realised only after claim adjudication and are **banned as Model B predictors**: `approved_amount, payment_days, revenue_leakage`.
