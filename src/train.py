"""
Train & evaluate all models with repeated K-fold cross-validation.

Why repeated CV?  EduPro has only 60 courses, so a single train/test split would
leave ~12 test rows and give a very unstable score.  We use 5-fold CV repeated
`N_REPEATS` times and report metrics from the pooled out-of-fold predictions of
each repeat (mean +/- std across repeats).

Outputs (reports/):
    cv_results.csv, oof_predictions.csv, feature_importance.csv,
    linear_coefficients.csv, redundancy_log.csv, best_models.json, course_table.csv
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RepeatedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_prep import build_course_table  # noqa: E402
from modeling import MODEL_NAMES, SEED, candidate_models, feature_lists, fit_models, make_pipeline, metrics  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"
N_REPEATS = 5
N_SPLITS = 5
TREE_MODELS = ("Random Forest", "Gradient Boosting")


def run_cv(table: pd.DataFrame):
    num_cols, cat_cols, dropped = feature_lists(table)
    feats = num_cols + cat_cols
    X = table[feats].reset_index(drop=True)
    price = table["CoursePrice"].to_numpy()
    y_enr, y_rev = table["Enrollments"].to_numpy(), table["Revenue"].to_numpy()
    n = len(table)

    models = candidate_models()
    kinds = ["Enrollments", "Revenue", "Revenue_struct"]
    oof = {(m, k): np.zeros((N_REPEATS, n)) for m in models for k in kinds}
    perm = defaultdict(list)

    rkf = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    t0 = time.time()
    for i, (tr, te) in enumerate(rkf.split(X)):
        rep = i // N_SPLITS
        for name, est in models.items():
            p_enr = make_pipeline(clone(est), num_cols, cat_cols).fit(X.iloc[tr], y_enr[tr])
            p_rev = make_pipeline(clone(est), num_cols, cat_cols).fit(X.iloc[tr], y_rev[tr])
            e_hat = p_enr.predict(X.iloc[te])
            oof[(name, "Enrollments")][rep, te] = e_hat
            oof[(name, "Revenue")][rep, te] = p_rev.predict(X.iloc[te])
            oof[(name, "Revenue_struct")][rep, te] = e_hat * price[te]   # structural: demand x price
            if name in TREE_MODELS:
                for tgt, pipe, yy in (("Enrollments", p_enr, y_enr), ("Revenue", p_rev, y_rev)):
                    r = permutation_importance(
                        pipe, X.iloc[te], yy[te], scoring="neg_root_mean_squared_error",
                        n_repeats=5, random_state=SEED,
                    )
                    perm[(tgt, name)].append(r.importances_mean)
        if (i + 1) % N_SPLITS == 0:
            print(f"  repeat {rep + 1}/{N_REPEATS} done  ({time.time() - t0:.0f}s)", flush=True)
    return feats, dropped, oof, perm


def summarise(table: pd.DataFrame, oof) -> pd.DataFrame:
    y = {"Enrollments": table["Enrollments"].to_numpy(), "Revenue": table["Revenue"].to_numpy()}
    cats = table["CourseCategory"].to_numpy()
    labels = {
        ("Enrollments", "Enrollments"): "Course enrollments",
        ("Revenue", "Revenue"): "Course revenue (direct model)",
        ("Revenue", "Revenue_struct"): "Course revenue (enrollments x price)",
    }
    rows = []
    for (m, kind), arr in oof.items():
        tgt = "Enrollments" if kind == "Enrollments" else "Revenue"
        per_rep = [metrics(y[tgt], arr[r]) for r in range(N_REPEATS)]
        rows.append(_row(labels[(tgt, kind)], m, per_rep))
        if tgt == "Revenue":  # category-level revenue = sum of course-level predictions
            cat_actual = pd.Series(y["Revenue"]).groupby(cats).sum()
            per_rep_c = []
            for r in range(N_REPEATS):
                cat_pred = pd.Series(arr[r]).groupby(cats).sum().reindex(cat_actual.index)
                per_rep_c.append(metrics(cat_actual.values, cat_pred.values))
            lab = "Category revenue (direct model)" if kind == "Revenue" else "Category revenue (enrollments x price)"
            rows.append(_row(lab, m, per_rep_c))
    return pd.DataFrame(rows)


def _row(target, model, per_rep):
    d = pd.DataFrame(per_rep)
    return {
        "Target": target, "Model": model,
        **{f"{k}": d[k].mean() for k in ["MAE", "RMSE", "R2"]},
        **{f"{k}_std": d[k].std(ddof=1) for k in ["MAE", "RMSE", "R2"]},
    }


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    table = build_course_table()
    table.to_csv(REPORTS / "course_table.csv", index=False)
    print(f"Course table: {table.shape}")

    print("Running repeated cross-validation ...")
    feats, dropped, oof, perm = run_cv(table)
    dropped.to_csv(REPORTS / "redundancy_log.csv", index=False)

    results = summarise(table, oof)
    results.to_csv(REPORTS / "cv_results.csv", index=False)

    # averaged out-of-fold predictions per course (for scatter plots in app / paper)
    pred = table[["CourseID", "CourseName", "CourseCategory", "CoursePrice", "Enrollments", "Revenue"]].copy()
    for (m, kind), arr in oof.items():
        pred[f"{m}|{kind}"] = arr.mean(axis=0)
    pred.to_csv(REPORTS / "oof_predictions.csv", index=False)

    # permutation importance (RMSE increase when a raw feature is shuffled; test folds only)
    rows = []
    for (tgt, m), lst in perm.items():
        a = np.vstack(lst)
        for j, f in enumerate(feats):
            rows.append({"Target": tgt, "Model": m, "Feature": f, "Importance": a[:, j].mean(), "Std": a[:, j].std(ddof=1)})
    pd.DataFrame(rows).to_csv(REPORTS / "feature_importance.csv", index=False)

    # standardised coefficients of the final linear models (fit on all 60 courses)
    coef_rows = []
    for tgt in ["Enrollments", "Revenue"]:
        fitted = fit_models(table, tgt, names=["Ridge", "Lasso"])
        for m, pipe in fitted.items():
            names = pipe.named_steps["pre"].get_feature_names_out()
            for nme, c in zip(names, pipe.named_steps["model"].coef_):
                coef_rows.append({"Target": tgt, "Model": m, "Feature": nme.split("__", 1)[1], "Coefficient": c})
    pd.DataFrame(coef_rows).to_csv(REPORTS / "linear_coefficients.csv", index=False)

    # best real model per target (excluding the mean baseline) by pooled-OOF RMSE
    best = {}
    for tgt in results["Target"].unique():
        sub = results[(results.Target == tgt)]
        base = sub[sub.Model == "Mean baseline"].iloc[0]
        real = sub[sub.Model != "Mean baseline"].sort_values("RMSE").iloc[0]
        best[tgt] = {
            "model": real.Model, "RMSE": real.RMSE, "R2": real.R2, "MAE": real.MAE,
            "baseline_RMSE": base.RMSE, "baseline_R2": base.R2,
            "beats_baseline": bool(real.RMSE < base.RMSE),
        }
    (REPORTS / "best_models.json").write_text(json.dumps(best, indent=2))

    pd.set_option("display.width", 220)
    show = results.copy()
    for c in ["MAE", "RMSE", "R2", "MAE_std", "RMSE_std", "R2_std"]:
        show[c] = show[c].round(3)
    print(show.to_string(index=False))
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
