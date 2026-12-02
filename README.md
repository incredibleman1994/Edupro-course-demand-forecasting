# 📈 EduPro - Predictive Modeling for Course Demand & Revenue Forecasting

Predicts **enrollments per course**, **revenue per course** and **revenue per category** for the EduPro online-learning platform, and turns the results into launch, pricing and instructor-planning recommendations.

| | |
|---|---|
| **Live app (Streamlit)** | `` |
| **Research paper** | `https://github.com/incredibleman1994/Edupro-course-demand-forecasting/blob/main/reports/EduPro_Research_Paper.docx` |
| **Project explanation video** | `` |
| **Internship experience & feedback video** | `` |

## Key findings (cross-validated)

| Target | Best model | RMSE | R² | Mean-baseline R² |
|---|---|---|---|---|
| Course enrollments | Random Forest ≈ GB ≈ Ridge | 13.0 | −0.10 | −0.05 |
| Course revenue (direct) | Lasso | $2,209 | 0.992 | −0.04 |
| Category revenue (direct) | Ridge | $1,974 | 0.999 | −0.03 |

* **Revenue is predictable, enrollment is not.** Revenue = enrollments × price, and price explains almost all revenue variance. Enrollment counts per course (mean ≈ 167, variance/mean = 0.94, Poisson dispersion test p = 0.79) are statistically indistinguishable from random variation, so no model beats "predict the average".
* **Course rating** is the only (weak) demand signal (Spearman ρ = 0.28, p = 0.03).
* **63 % of courses are free** and earn nothing; AI, Business and Project Management produce ~61 % of revenue; Machine Learning and Marketing attract ~800 enrollments each with almost no revenue.
* **Two instructors teach ~61 % of all enrollments** (key-person risk).
* Monthly revenue is flat (trend p = 0.75): ~$75k/month run-rate outlook.

The app and paper are explicit about these limits (prediction intervals, baselines, diagnostics) instead of over-claiming.

## Repository structure
```
├── app.py                      # Streamlit dashboard (5 modules)
├── requirements.txt
├── data/EduPro_Online_Platform.xlsx
├── src/
│   ├── data_prep.py            # merge, aggregate, feature engineering, redundancy filter
│   ├── modeling.py             # preprocessing pipeline + candidate models
│   ├── train.py                # repeated-CV evaluation, permutation importance -> reports/
│   └── make_figures.py         # static figures for the paper
├── notebooks/EduPro_Course_Demand_Forecasting.ipynb   # full walkthrough (executed)
└── reports/                    # cv_results.csv, feature_importance.csv, figures/ ...
```

## Methodology
1. **Data preparation** - merge Transactions ↔ Courses ↔ Teachers; aggregate to one row per course (60 rows).
2. **Feature engineering** - price bands, duration buckets, rating tiers, level encoding, instructor experience buckets, instructor rating, expertise-category match score.
3. **Preprocessing** - one-hot encoding, standardisation (inside the pipeline), redundancy filter (|r| ≥ 0.90).
4. **Models** - Linear, Ridge, Lasso, Random Forest, Gradient Boosting vs a mean baseline.
5. **Evaluation** - MAE, RMSE, R² using 5-fold CV × 5 repeats (60 rows are too few for one split); tuning happens inside each fold.
6. **Interpretation** - permutation importance (held-out folds), standardised coefficients, partial-dependence price curve.

## Run locally
```bash
pip install -r requirements.txt
python src/train.py          # ~2 min: re-creates everything in reports/
python src/make_figures.py   # optional: figures
streamlit run app.py
```
The app re-fits the final models on start-up from the Excel file, so there are no pickle files to go stale.

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a **public GitHub repo** (keep `app.py` at the repo root).
2. Go to <https://share.streamlit.io> → **Create app** → choose the repo, branch `main`, main file `app.py`.
3. Click **Deploy**, then copy the public URL into the table above.

## Limitations
60 courses and one year of data (no seasonality/long-run trend); course→instructor link exists only via transactions and is dominated by two instructors; revenue targets contain price mechanically; no external demand drivers (marketing spend, launch dates) are available.
