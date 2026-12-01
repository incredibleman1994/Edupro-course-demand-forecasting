# Submission checklist

| # | Item | Status | Link |
|---|------|--------|------|
| 1 | GitHub repository (public) | ☐ | |
| 2 | Research paper (EDA, insights, recommendations) | ☐ | |
| 3 | Deployed Streamlit app | ☐ | |
| 4 | Project explanation video | ☐ | |
| 5 | Internship experience & feedback video | ☐ | |
| 6 | Executive summary for government stakeholders | ☐ | |

## 1. GitHub
Push the whole folder (keep `app.py` and `requirements.txt` at the repo root). Add the live-app and video links to the table at the top of `README.md`.

## 2. Research paper link
The task says "approved or published, **if applicable**". Easiest honest options: share the Google Doc / PDF link, add the PDF to the repo (`docs/`), or upload it to Zenodo (free, gives a DOI). Write "N/A - not yet peer reviewed" if it has not been approved or published.

## 3. Deployed app
share.streamlit.io → Create app → select repo → main file `app.py` → Deploy. Open the URL in a private window to confirm it loads before submitting.

## 4. Project explanation video (5-7 min) - suggested outline
| Time | What to show / say |
|------|--------------------|
| 0:00-0:30 | Who you are, the business problem: EduPro plans courses by intuition; goal = predict demand and revenue. |
| 0:30-1:30 | Data: 4 sheets (3,000 users, 60 teachers, 60 courses, 10,000 transactions); how you merged and aggregated to 60 course rows. |
| 1:30-2:30 | Feature engineering and preprocessing (price bands, rating tiers, expertise match; one-hot, scaling, redundancy filter). |
| 2:30-3:30 | Models and evaluation: Linear, Ridge, Lasso, Random Forest, Gradient Boosting vs mean baseline; why repeated cross-validation (only 60 rows). |
| 3:30-4:30 | Results: revenue R² ≈ 0.99 (driven by price); enrollment models do **not** beat the mean - explain the dispersion test (variance/mean = 0.94). |
| 4:30-6:00 | Live demo of the Streamlit app: what-if prediction, revenue forecast, feature importance, category comparison. |
| 6:00-7:00 | Recommendations, limitations, what extra data you would collect. |

## 5. Internship experience & feedback video (2-3 min)
This one must be in **your own words** and from your real experience. Suggested prompts:
1. Which organisation/program, your role, and the duration.
2. What you worked on and the main skills you used or learned (Python, pandas, scikit-learn, Streamlit, statistics, communication).
3. The hardest challenge (e.g. discovering that enrollments behave like random noise) and how you handled it.
4. What you would improve in the program, and one piece of advice for future interns.
5. A short thank-you.
