"""
EduPro - Course Demand & Revenue Forecasting  (Streamlit dashboard)

Run locally:   streamlit run app.py
Modules:       1) Demand prediction   2) Revenue forecast   3) Feature importance
               4) Category comparison 5) Model performance & diagnostics
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data_prep import LEVEL_ORDER, build_course_table, monthly_table  # noqa: E402
from modeling import feature_lists, fit_models  # noqa: E402

REPORTS = ROOT / "reports"
Z90 = 1.645  # 90 % interval multiplier

st.set_page_config(page_title="EduPro | Demand & Revenue Forecasting", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------- #
# Data / models (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_data():
    return {
        "table": build_course_table(),
        "monthly": monthly_table(),
        "cv": pd.read_csv(REPORTS / "cv_results.csv"),
        "imp": pd.read_csv(REPORTS / "feature_importance.csv"),
        "coef": pd.read_csv(REPORTS / "linear_coefficients.csv"),
        "oof": pd.read_csv(REPORTS / "oof_predictions.csv"),
        "best": json.loads((REPORTS / "best_models.json").read_text()),
    }


@st.cache_resource(show_spinner="Training models on the EduPro data ...")
def get_models():
    table = build_course_table()
    return {t: fit_models(table, t) for t in ["Enrollments", "Revenue"]}


D = load_data()
TABLE, MONTHLY, CV, IMP, COEF, OOF, BEST = (D[k] for k in ["table", "monthly", "cv", "imp", "coef", "oof", "best"])
MODELS = get_models()
NUM_COLS, CAT_COLS, _ = feature_lists(TABLE)
FEATS = NUM_COLS + CAT_COLS
CATEGORIES = sorted(TABLE["CourseCategory"].unique())
ENR_MODELS = list(MODELS["Enrollments"].keys())
BEST_ENR = BEST["Course enrollments"]["model"]
BEST_REV = BEST["Course revenue (direct model)"]["model"]
SENIOR_FIT = np.polyfit(TABLE["TeacherExperience"], TABLE["SeniorShare"], 1)


def cv_rmse(target_label: str, model: str) -> float:
    row = CV[(CV.Target == target_label) & (CV.Model == model)]
    return float(row["RMSE"].iloc[0])


def money(x: float) -> str:
    return f"${x:,.0f}"


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("📈 EduPro - Course Demand & Revenue Forecasting")
st.caption(
    "Predictive intelligence for course launches, pricing and instructor planning. "
    f"Built on {len(TABLE)} courses, {int(TABLE.Enrollments.sum()):,} enrollments "
    f"({MONTHLY.Month.min():%b %Y} - {MONTHLY.Month.max():%b %Y})."
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Courses", len(TABLE))
k2.metric("Total enrollments", f"{int(TABLE.Enrollments.sum()):,}")
k3.metric("Total revenue", money(TABLE.Revenue.sum()))
k4.metric("Free courses", f"{(TABLE.CoursePrice == 0).mean():.0%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🎯 Demand prediction", "💰 Revenue forecast", "🔍 Feature importance", "📊 Category comparison", "🧪 Model performance"]
)

# --------------------------------------------------------------------------- #
# 1. Demand prediction dashboard
# --------------------------------------------------------------------------- #
with tab1:
    st.subheader("What-if: predict enrollments & revenue for a planned course")
    left, right = st.columns([1, 1.3])
    with left:
        cat = st.selectbox("Course category", CATEGORIES, index=CATEGORIES.index("Data Science"))
        level = st.selectbox("Course level", list(LEVEL_ORDER), index=1)
        price = st.slider("Course price ($)", 0, 500, 100, step=5, help="0 = free course")
        duration = st.slider("Course duration (hours)", 1.0, 50.0, 28.0, step=0.5)
        c_rating = st.slider("Expected course rating", 1.0, 5.0, float(round(TABLE.CourseRating.median(), 1)), step=0.1)
        t_rating = st.slider("Instructor rating", 1.0, 5.0, float(round(TABLE.TeacherRating.median(), 1)), step=0.1)
        t_exp = st.slider("Instructor experience (years)", 1.0, 25.0, float(round(TABLE.TeacherExperience.median(), 1)), step=0.5)
        match = st.slider("Share of enrollments taught by a category expert", 0.0, 1.0, float(round(TABLE.ExpertiseMatch.median(), 2)), step=0.05)
        model_name = st.selectbox("Enrollment model", ENR_MODELS, index=ENR_MODELS.index(BEST_ENR))

        oor = [
            n for n, v, c in [("instructor rating", t_rating, "TeacherRating"), ("instructor experience", t_exp, "TeacherExperience"),
                              ("course rating", c_rating, "CourseRating"), ("duration", duration, "CourseDuration")]
            if not (TABLE[c].min() <= v <= TABLE[c].max())
        ]
        if oor:
            st.warning(
                "Outside the range seen in the training data for: " + ", ".join(oor) +
                ". Treat the prediction as an extrapolation. "
                f"(Course-level instructor experience in the data spans {TABLE.TeacherExperience.min():.1f}-{TABLE.TeacherExperience.max():.1f} yrs, "
                f"rating {TABLE.TeacherRating.min():.2f}-{TABLE.TeacherRating.max():.2f}.)"
            )

    row = pd.DataFrame([{
        "CoursePrice": price, "CourseDuration": duration, "CourseRating": c_rating,
        "TeacherRating": t_rating, "TeacherExperience": t_exp, "ExpertiseMatch": match,
        "SeniorShare": float(np.clip(np.polyval(SENIOR_FIT, t_exp), 0, 1)),
        "LevelCode": LEVEL_ORDER[level], "IsPaid": int(price > 0), "CourseCategory": cat,
    }])[FEATS]

    enr = float(MODELS["Enrollments"][model_name].predict(row)[0])
    err = Z90 * cv_rmse("Course enrollments", model_name)
    lo, hi = max(enr - err, 0), enr + err
    rev_struct = enr * price
    rev_direct = max(float(MODELS["Revenue"][BEST_REV].predict(row)[0]), 0)
    avg_enr = TABLE.Enrollments.mean()

    with right:
        m1, m2 = st.columns(2)
        m1.metric("Predicted enrollments (per year)", f"{enr:,.0f}", f"{(enr / avg_enr - 1):+.1%} vs platform avg ({avg_enr:.0f})")
        m2.metric("Predicted revenue = enrollments x price", money(rev_struct))
        st.caption(
            f"90% range for enrollments: **{lo:,.0f} - {hi:,.0f}** (based on cross-validated error of the {model_name} model) -> "
            f"revenue range **{money(lo * price)} - {money(hi * price)}**. "
            f"Direct revenue model ({BEST_REV}) cross-check: **{money(rev_direct)}**."
        )
        preds = pd.DataFrame({"Model": ENR_MODELS, "Predicted enrollments": [float(MODELS["Enrollments"][m].predict(row)[0]) for m in ENR_MODELS]})
        fig = px.bar(preds, x="Model", y="Predicted enrollments", text_auto=".0f", title="Prediction by model")
        fig.add_hline(y=avg_enr, line_dash="dash", annotation_text="platform average", annotation_position="top left")
        fig.update_yaxes(range=[min(preds["Predicted enrollments"].min(), avg_enr) * 0.8, max(preds["Predicted enrollments"].max(), avg_enr) * 1.1])
        fig.update_layout(height=330, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    b = BEST["Course enrollments"]
    st.info(
        f"**How reliable is the demand model?** Cross-validated R² of the best enrollment model is **{b['R2']:.2f}** "
        f"(always predicting the platform average scores {b['baseline_R2']:.2f}). Enrollment counts per course are statistically "
        "indistinguishable from random variation around ~167 (see *Model performance* tab), so use this tab as a "
        "planning baseline with an uncertainty band - revenue differences are driven mainly by **price**."
    )

# --------------------------------------------------------------------------- #
# 2. Revenue forecast visualisations
# --------------------------------------------------------------------------- #
with tab2:
    st.subheader("Platform revenue: history and 3-month outlook")
    c1, c2 = st.columns([1, 3])
    with c1:
        scope = st.selectbox("Scope", ["All categories"] + CATEGORIES)
        method = st.radio("Forecast method", ["Run-rate (average of last 6 months)", "Linear trend"])
        horizon = 3
    sub = MONTHLY if scope == "All categories" else MONTHLY[MONTHLY.CourseCategory == scope]
    series = sub.groupby("Month")["Revenue"].sum().sort_index()
    x = np.arange(len(series))
    if method.startswith("Linear"):
        slope, intercept, _, p_trend, _ = stats.linregress(x, series.values)
        fit = intercept + slope * x
        fc = intercept + slope * np.arange(len(series), len(series) + horizon)
    else:
        fit = np.full(len(series), series.iloc[-6:].mean())
        fc = np.full(horizon, series.iloc[-6:].mean())
        slope, p_trend = np.polyfit(x, series.values, 1)[0], stats.linregress(x, series.values).pvalue
    if np.isnan(p_trend):  # constant series (e.g. a category with no paid courses)
        p_trend = 1.0
    resid_sd = float(np.std(series.values - fit, ddof=1)) if series.std() > 0 else 0.0
    future = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines+markers", name="Actual revenue"))
    fig.add_trace(go.Scatter(x=future, y=fc, mode="lines+markers", name="Forecast", line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=list(future) + list(future[::-1]), y=list(fc + Z90 * resid_sd) + list((fc - Z90 * resid_sd)[::-1]),
                             fill="toself", line=dict(width=0), name="90% band", opacity=0.25))
    fig.update_layout(height=360, margin=dict(t=30, b=10), yaxis_title="Monthly revenue ($)")
    with c2:
        st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Forecast for {future[0]:%b %Y}-{future[-1]:%b %Y}: **{money(fc.sum())}** total (90% band per month +/- {money(Z90 * resid_sd)}). "
        f"Trend test over the 12 observed months: p = {p_trend:.2f} -> "
        + ("no statistically significant trend, so a flat run-rate is the most defensible outlook." if p_trend > 0.05 else "a statistically significant trend is present.")
    )

    st.subheader("Course- and category-level revenue: predicted vs actual (out-of-fold)")
    a, b_ = st.columns(2)
    approach = a.radio("Approach", ["Direct revenue model", "Enrollments x price"], horizontal=True)
    kind = "Revenue" if approach.startswith("Direct") else "Revenue_struct"
    models_for_plot = [m for m in ENR_MODELS if m != "Mean baseline"]
    default_m = BEST_REV if kind == "Revenue" else BEST_ENR
    model_pick = b_.selectbox("Model", models_for_plot, index=models_for_plot.index(default_m))
    col = f"{model_pick}|{kind}"
    o = OOF.copy()
    g1, g2 = st.columns(2)
    f1 = px.scatter(o, x="Revenue", y=col, color="CourseCategory", hover_name="CourseName",
                    labels={"Revenue": "Actual revenue ($)", col: "Predicted revenue ($)"}, title="Courses (each dot = 1 course)")
    mx = float(max(o["Revenue"].max(), o[col].max()))
    f1.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dash", color="grey"), name="perfect"))
    f1.update_layout(height=380, margin=dict(t=50, b=10))
    g1.plotly_chart(f1, width="stretch")
    cat_df = o.groupby("CourseCategory").agg(Actual=("Revenue", "sum"), Predicted=(col, "sum")).reset_index().melt("CourseCategory", var_name="Type", value_name="Revenue")
    f2 = px.bar(cat_df, x="CourseCategory", y="Revenue", color="Type", barmode="group", title="Category revenue: actual vs predicted")
    f2.update_layout(height=380, margin=dict(t=50, b=10), xaxis_title=None)
    g2.plotly_chart(f2, width="stretch")

# --------------------------------------------------------------------------- #
# 3. Feature-importance explorer
# --------------------------------------------------------------------------- #
with tab3:
    st.subheader("What drives demand and revenue?")
    f_a, f_b = st.columns(2)
    tgt = f_a.radio("Target", ["Enrollments", "Revenue"], horizontal=True)
    mdl = f_b.radio("Model", ["Random Forest", "Gradient Boosting"], horizontal=True)
    d = IMP[(IMP.Target == tgt) & (IMP.Model == mdl)].sort_values("Importance")
    fig = go.Figure(go.Bar(x=d["Importance"], y=d["Feature"], orientation="h", error_x=dict(type="data", array=d["Std"])))
    unit = "extra prediction error (RMSE) when the feature is shuffled" + (" - in enrollments" if tgt == "Enrollments" else " - in dollars")
    fig.update_layout(height=380, margin=dict(t=30, b=10), xaxis_title=f"Permutation importance: {unit}")
    st.plotly_chart(fig, width="stretch")
    st.caption("Computed only on held-out folds (5-fold CV x 5 repeats). Bars close to zero or with error bars crossing zero indicate no reliable predictive contribution.")

    st.markdown("#### Standardised coefficients (linear models, fitted on all courses)")
    lm = st.radio("Linear model", ["Ridge", "Lasso"], horizontal=True)
    cdf = COEF[(COEF.Target == tgt) & (COEF.Model == lm)].copy()
    cdf = cdf.reindex(cdf["Coefficient"].abs().sort_values().index).tail(15)
    fig = px.bar(cdf, x="Coefficient", y="Feature", orientation="h")
    fig.update_layout(height=420, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Price sensitivity (partial dependence)")
    pm = st.selectbox("Enrollment model for the curve", [m for m in ENR_MODELS if m != "Mean baseline"], index=[m for m in ENR_MODELS if m != "Mean baseline"].index(BEST_ENR))
    prices = np.arange(0, 505, 25)
    avg_pred = []
    for p in prices:
        tmp = TABLE[FEATS].copy()
        tmp["CoursePrice"], tmp["IsPaid"] = p, int(p > 0)
        avg_pred.append(float(MODELS["Enrollments"][pm].predict(tmp).mean()))
    pdp = pd.DataFrame({"Price": prices, "Enrollments": avg_pred})
    pdp["Revenue"] = pdp["Enrollments"] * pdp["Price"]
    p1, p2 = st.columns(2)
    p1.plotly_chart(px.line(pdp, x="Price", y="Enrollments", markers=True, title="Predicted enrollments vs price").update_layout(height=320), width="stretch")
    p2.plotly_chart(px.line(pdp, x="Price", y="Revenue", markers=True, title="Implied revenue per course vs price").update_layout(height=320), width="stretch")
    rho, pv = stats.spearmanr(TABLE.CoursePrice, TABLE.Enrollments)
    st.caption(
        f"Observed price-enrollment rank correlation: rho = {rho:.2f} (p = {pv:.2f}) - no statistically reliable price sensitivity. "
        "The curve is flat/stepwise because the model finds little price signal; only 22 of 60 courses are paid, so treat prices far "
        "from the observed range as untested and validate with an A/B price test."
    )

# --------------------------------------------------------------------------- #
# 4. Category-level comparison
# --------------------------------------------------------------------------- #
with tab4:
    st.subheader("Category-level demand comparison")
    lv = st.multiselect("Course level", list(LEVEL_ORDER), default=list(LEVEL_ORDER))
    t = TABLE[TABLE.CourseLevel.isin(lv)] if lv else TABLE
    cat_tbl = t.groupby("CourseCategory").agg(
        Courses=("CourseID", "count"), Enrollments=("Enrollments", "sum"), Revenue=("Revenue", "sum"),
        AvgEnrollPerCourse=("Enrollments", "mean"), AvgPrice=("CoursePrice", "mean"),
        PaidShare=("IsPaid", "mean"), AvgRating=("CourseRating", "mean"),
    ).reset_index()
    cat_tbl["RevenuePerEnrollment"] = cat_tbl["Revenue"] / cat_tbl["Enrollments"]
    metric = st.selectbox("Rank categories by", ["Enrollments", "Revenue", "AvgEnrollPerCourse", "RevenuePerEnrollment", "AvgRating", "PaidShare"])
    c_a, c_b = st.columns(2)
    c_a.plotly_chart(px.bar(cat_tbl.sort_values(metric), x=metric, y="CourseCategory", orientation="h", title=f"{metric} by category").update_layout(height=430), width="stretch")
    sc = px.scatter(cat_tbl, x="Enrollments", y="Revenue", size="Courses", color="PaidShare", hover_name="CourseCategory", text="CourseCategory",
                    title="Demand vs monetisation (bubble = #courses)", color_continuous_scale="Viridis")
    sc.update_traces(textposition="top center").update_layout(height=430)
    c_b.plotly_chart(sc, width="stretch")
    st.dataframe(
        cat_tbl.sort_values("Revenue", ascending=False).style.format(
            {"Enrollments": "{:,.0f}", "Revenue": "${:,.0f}", "AvgEnrollPerCourse": "{:.0f}", "AvgPrice": "${:.0f}", "PaidShare": "{:.0%}", "AvgRating": "{:.2f}", "RevenuePerEnrollment": "${:.2f}"}),
        width="stretch", hide_index=True,
    )

# --------------------------------------------------------------------------- #
# 5. Model performance & diagnostics
# --------------------------------------------------------------------------- #
with tab5:
    st.subheader("Model performance (5-fold CV x 5 repeats, pooled out-of-fold)")
    target_pick = st.selectbox("Target", sorted(CV.Target.unique()), index=sorted(CV.Target.unique()).index("Course enrollments"))
    r = CV[CV.Target == target_pick].copy()
    r["Model"] = pd.Categorical(r["Model"], ["Mean baseline", "Linear Regression", "Ridge", "Lasso", "Random Forest", "Gradient Boosting"])
    r = r.sort_values("Model")
    show = r[["Model", "MAE", "RMSE", "R2", "RMSE_std", "R2_std"]].rename(columns={"RMSE_std": "RMSE (sd)", "R2_std": "R2 (sd)"})
    st.dataframe(show.style.format({c: "{:,.3f}" if c.startswith("R2") else "{:,.1f}" for c in show.columns if c != "Model"}), width="stretch", hide_index=True)
    st.plotly_chart(px.bar(r, x="Model", y="RMSE", color="Model", title="RMSE (lower is better)").update_layout(height=330, showlegend=False), width="stretch")

    st.markdown("#### Why is enrollment hard to predict?")
    e = TABLE["Enrollments"]
    chi = float(((e - e.mean()) ** 2 / e.mean()).sum())
    p_disp = float(2 * min(stats.chi2.cdf(chi, len(e) - 1), stats.chi2.sf(chi, len(e) - 1)))
    d1, d2, d3 = st.columns(3)
    d1.metric("Mean enrollments / course", f"{e.mean():.1f}")
    d2.metric("Variance / mean", f"{e.var() / e.mean():.2f}", help="1.0 = pure random (Poisson) variation")
    d3.metric("Dispersion test p-value", f"{p_disp:.2f}", help="p > 0.05: cannot reject pure random variation")
    corr = []
    for c in ["CoursePrice", "CourseDuration", "CourseRating", "TeacherRating", "TeacherExperience", "ExpertiseMatch", "LevelCode"]:
        rho, pv = stats.spearmanr(TABLE[c], e)
        corr.append({"Feature": c, "Spearman rho": rho, "p-value": pv})
    st.dataframe(pd.DataFrame(corr).style.format({"Spearman rho": "{:+.2f}", "p-value": "{:.3f}"}), width="stretch", hide_index=True)
    st.markdown(
        "- Course enrollments vary no more than random chance would produce, and the only feature with a (weak) relationship is **course rating**.\n"
        "- Revenue is predicted accurately (R² ~ 0.99) because it equals enrollments x price and demand per course is nearly constant; "
        "**price is the dominant driver**.\n"
        "- Two instructors account for ~61% of all enrollments, so instructor-level features barely vary between courses."
    )
