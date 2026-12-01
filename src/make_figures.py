"""Create the static figures used in the research paper / README (reports/figures/*.png)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_prep import load_raw, monthly_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
BLUE, ORANGE, GREY = "#2f6db5", "#e07b39", "#8a8a8a"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def main():
    t = pd.read_csv(REP / "course_table.csv")
    cv = pd.read_csv(REP / "cv_results.csv")
    imp = pd.read_csv(REP / "feature_importance.csv")
    oof = pd.read_csv(REP / "oof_predictions.csv")
    raw = load_raw()

    # 1. EDA overview ------------------------------------------------------- #
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    e = t["Enrollments"]
    ax[0, 0].hist(e, bins=14, color=BLUE, alpha=0.85, density=True, label="Observed")
    xs = np.arange(e.min() - 5, e.max() + 5)
    ax[0, 0].plot(xs, stats.norm.pdf(xs, e.mean(), np.sqrt(e.mean())), color=ORANGE, lw=2, label="Pure random (Poisson) variation")
    ax[0, 0].set(title="Enrollments per course", xlabel="Enrollments (2025)", ylabel="Density"); ax[0, 0].legend(fontsize=8)
    cr = t.groupby("CourseCategory")["Revenue"].sum().sort_values()
    ax[0, 1].barh(cr.index, cr.values / 1000, color=BLUE); ax[0, 1].set(title="Revenue by category", xlabel="Revenue ($ thousand)")
    ax[1, 0].hist([t.loc[t.CoursePrice == 0, "CoursePrice"], t.loc[t.CoursePrice > 0, "CoursePrice"]], bins=np.linspace(0, 500, 11),
                  stacked=True, color=[GREY, BLUE], label=["Free (38)", "Paid (22)"])
    ax[1, 0].set(title="Course price distribution", xlabel="Price ($)", ylabel="Courses"); ax[1, 0].legend()
    order = ["Low (<2.5)", "Medium (2.5-3.5)", "High (3.5-4.5)", "Top (4.5+)"]
    sns.boxplot(data=t, x="RatingTier", y="Enrollments", order=order, ax=ax[1, 1], color=BLUE, width=0.55)
    ax[1, 1].set(title="Enrollments by course-rating tier", xlabel="", ylabel="Enrollments"); ax[1, 1].tick_params(axis="x", labelsize=8)
    save(fig, "fig1_eda_overview.png")

    # 2. Correlation heatmap -------------------------------------------------- #
    cols = ["Enrollments", "Revenue", "CoursePrice", "CourseDuration", "CourseRating", "TeacherRating", "TeacherExperience", "ExpertiseMatch", "SeniorShare", "LevelCode"]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(t[cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "Spearman rho"})
    ax.set_title("Rank correlations (course level, n = 60)")
    save(fig, "fig2_correlation.png")

    # 3. Model comparison ----------------------------------------------------- #
    order_m = ["Mean baseline", "Linear Regression", "Ridge", "Lasso", "Random Forest", "Gradient Boosting"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, (lab, ttl, unit) in zip(ax, [("Course enrollments", "Enrollments - RMSE", "enrollments"), ("Course revenue (direct model)", "Course revenue - RMSE", "$"),
                                        ("Category revenue (direct model)", "Category revenue - RMSE", "$")]):
        d = cv[cv.Target == lab].set_index("Model").loc[order_m]
        colors = [GREY] + [BLUE] * 5
        a.bar(range(6), d["RMSE"], yerr=d["RMSE_std"], color=colors, capsize=3)
        a.set_xticks(range(6)); a.set_xticklabels([m.replace(" ", "\n") for m in order_m], fontsize=8); a.set_title(ttl)
        a.set_ylabel(f"RMSE ({unit})")
        for i, (v, r2) in enumerate(zip(d["RMSE"], d["R2"])):
            a.text(i, v, f"R²={r2:.2f}", ha="center", va="bottom", fontsize=7.5)
    save(fig, "fig3_model_comparison.png")

    # 4. Predicted vs actual -------------------------------------------------- #
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(oof["Enrollments"], oof["Random Forest|Enrollments"], color=BLUE, alpha=0.8)
    lim = [oof["Enrollments"].min() - 5, oof["Enrollments"].max() + 5]
    ax[0].plot(lim, lim, "--", color=GREY); ax[0].axhline(t.Enrollments.mean(), color=ORANGE, lw=1, label="platform average")
    ax[0].set(title="Enrollments: out-of-fold prediction (Random Forest)", xlabel="Actual", ylabel="Predicted"); ax[0].legend()
    ax[1].scatter(oof["Revenue"] / 1000, oof["Lasso|Revenue"] / 1000, color=BLUE, alpha=0.8)
    m = oof["Revenue"].max() / 1000
    ax[1].plot([0, m], [0, m], "--", color=GREY)
    ax[1].set(title="Course revenue: out-of-fold prediction (Lasso)", xlabel="Actual ($ thousand)", ylabel="Predicted ($ thousand)")
    save(fig, "fig4_pred_vs_actual.png")

    # 5. Feature importance --------------------------------------------------- #
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for a, (tg, ttl, unit) in zip(ax, [("Enrollments", "Enrollments", "RMSE increase (enrollments)"), ("Revenue", "Revenue", "RMSE increase ($)")]):
        d = imp[(imp.Target == tg) & (imp.Model == "Random Forest")].sort_values("Importance")
        a.barh(d["Feature"], d["Importance"], xerr=d["Std"], color=BLUE, capsize=2)
        a.axvline(0, color="k", lw=0.8); a.set(title=f"Permutation importance - {ttl} (Random Forest)", xlabel=unit)
    save(fig, "fig5_feature_importance.png")

    # 6. Category revenue: actual vs predicted ------------------------------- #
    c = oof.groupby("CourseCategory").agg(Actual=("Revenue", "sum"), Predicted=("Ridge|Revenue", "sum")).sort_values("Actual", ascending=False) / 1000
    fig, ax = plt.subplots(figsize=(11, 4.6))
    c.plot.bar(ax=ax, color=[BLUE, ORANGE], width=0.8)
    ax.set(title="Category revenue: actual vs out-of-fold prediction (Ridge)", ylabel="Revenue ($ thousand)", xlabel="")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    save(fig, "fig6_category_revenue.png")

    # 7. Monthly revenue + run-rate outlook ---------------------------------- #
    mth = monthly_table().groupby("Month")["Revenue"].sum()
    rr, sd = mth.iloc[-6:].mean(), mth.std(ddof=1)
    fut = pd.date_range(mth.index[-1] + pd.offsets.MonthBegin(1), periods=3, freq="MS")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(mth.index, mth.values / 1000, marker="o", color=BLUE, label="Actual")
    ax.plot(fut, [rr / 1000] * 3, "--o", color=ORANGE, label="Run-rate forecast")
    ax.fill_between(fut, (rr - 1.645 * sd) / 1000, (rr + 1.645 * sd) / 1000, color=ORANGE, alpha=0.2, label="90% band")
    ax.set(title="Monthly platform revenue and 3-month outlook", ylabel="$ thousand"); ax.legend()
    save(fig, "fig7_monthly_forecast.png")

    # 8. Instructor concentration -------------------------------------------- #
    tx, th = raw["Transactions"], raw["Teachers"].set_index("TeacherID")
    s = tx["TeacherID"].value_counts()
    top = s.head(8)
    labels = [f"{i}\n{th.loc[i, 'Expertise'][:14]}" for i in top.index]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(labels, top.values / len(tx) * 100, color=[ORANGE, ORANGE] + [BLUE] * 6)
    ax.set(title="Share of all enrollments by instructor (top 8 of 60)", ylabel="% of enrollments")
    for i, v in enumerate(top.values):
        ax.text(i, v / len(tx) * 100, f"{v / len(tx):.1%}", ha="center", va="bottom", fontsize=8)
    save(fig, "fig8_instructor_concentration.png")
    print("saved", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
