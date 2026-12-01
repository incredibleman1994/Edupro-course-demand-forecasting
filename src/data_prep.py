"""
Data preparation & feature engineering for the EduPro course-demand project.

Pipeline
--------
1. Load the four sheets of the EduPro workbook.
2. Merge Transactions <-> Courses <-> Teachers.
3. Aggregate to ONE ROW PER COURSE (targets: Enrollments, Revenue).
4. Engineer course- and instructor-level features (price bands, duration
   buckets, rating tiers, experience buckets, expertise-category match ...).
5. Handle missing / sparse values and prune redundant features.

Run `python src/data_prep.py` to print a quick data-quality summary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "EduPro_Online_Platform.xlsx"

LEVEL_ORDER = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}

# Continuous columns first -> they win when two features are redundant.
CANDIDATE_NUMERIC = [
    "CoursePrice",
    "CourseDuration",
    "CourseRating",
    "TeacherRating",
    "TeacherExperience",
    "ExpertiseMatch",
    "SeniorShare",
    "LevelCode",
    # engineered buckets (ordinal codes) - candidates for pruning
    "PriceBandCode",
    "DurationBucketCode",
    "RatingTierCode",
    "IsPaid",
]


# --------------------------------------------------------------------------- #
# 1. Load
# --------------------------------------------------------------------------- #
def load_raw(path: Path | str = DATA_PATH) -> dict[str, pd.DataFrame]:
    xl = pd.ExcelFile(path)
    return {s: xl.parse(s) for s in ["Users", "Teachers", "Courses", "Transactions"]}


# --------------------------------------------------------------------------- #
# 2-3. Merge + aggregate
# --------------------------------------------------------------------------- #
def merge_transactions(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Transaction-level table with course AND teacher attributes attached."""
    tx = raw["Transactions"].copy()
    tx["TransactionDate"] = pd.to_datetime(tx["TransactionDate"])
    courses = raw["Courses"]
    teachers = raw["Teachers"][["TeacherID", "Expertise", "YearsOfExperience", "TeacherRating"]]
    teachers = teachers.rename(columns={"TeacherRating": "TeacherRatingTx"})
    df = tx.merge(courses, on="CourseID", how="left", validate="m:1")
    df = df.merge(teachers, on="TeacherID", how="left", validate="m:1")
    df["ExpertiseMatchTx"] = (df["Expertise"] == df["CourseCategory"]).astype(int)
    df["ExperienceBucket"] = pd.cut(
        df["YearsOfExperience"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["Junior (0-3y)", "Mid (4-7y)", "Senior (8y+)"],
    )
    df["SeniorTx"] = (df["YearsOfExperience"] >= 8).astype(int)
    return df


def aggregate_to_course(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per course with targets + instructor features."""
    tx = merge_transactions(raw)
    agg = tx.groupby("CourseID").agg(
        Enrollments=("TransactionID", "count"),
        Revenue=("Amount", "sum"),
        UniqueLearners=("UserID", "nunique"),
        NumInstructors=("TeacherID", "nunique"),
        TeacherRating=("TeacherRatingTx", "mean"),          # enrollment-weighted
        TeacherExperience=("YearsOfExperience", "mean"),    # enrollment-weighted
        ExpertiseMatch=("ExpertiseMatchTx", "mean"),        # share of enrollments w/ matching expert
        SeniorShare=("SeniorTx", "mean"),                   # share taught by 8y+ instructors
    )
    courses = raw["Courses"].merge(agg, on="CourseID", how="left")
    # courses with no transactions -> zero demand, not missing
    for col in ["Enrollments", "Revenue", "UniqueLearners", "NumInstructors"]:
        courses[col] = courses[col].fillna(0)
    return courses


# --------------------------------------------------------------------------- #
# 4. Feature engineering
# --------------------------------------------------------------------------- #
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- missing-value handling (none in this file, but the pipeline is robust)
    for col in ["CourseRating", "TeacherRating", "TeacherExperience", "ExpertiseMatch", "SeniorShare"]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df.groupby("CourseCategory")[col].transform("median"))
            df[col] = df[col].fillna(df[col].median())

    # --- course features
    df["IsPaid"] = (df["CoursePrice"] > 0).astype(int)
    paid = df.loc[df["CoursePrice"] > 0, "CoursePrice"]
    q1, q2 = paid.quantile([1 / 3, 2 / 3])
    df["PriceBand"] = pd.cut(
        df["CoursePrice"],
        bins=[-np.inf, 0, q1, q2, np.inf],
        labels=["Free", "Low", "Medium", "High"],
    )
    df["DurationBucket"] = pd.cut(
        df["CourseDuration"],
        bins=[0, 15, 30, 45, np.inf],
        labels=["Short (<15h)", "Medium (15-30h)", "Long (30-45h)", "Extended (45h+)"],
    )
    df["RatingTier"] = pd.cut(
        df["CourseRating"],
        bins=[0, 2.5, 3.5, 4.5, 5.01],
        labels=["Low (<2.5)", "Medium (2.5-3.5)", "High (3.5-4.5)", "Top (4.5+)"],
        right=False,
    )
    df["LevelCode"] = df["CourseLevel"].map(LEVEL_ORDER)

    # --- instructor features (course-level)
    df["ExperienceBucket"] = pd.cut(
        df["TeacherExperience"],
        bins=[-np.inf, df["TeacherExperience"].quantile(1 / 3), df["TeacherExperience"].quantile(2 / 3), np.inf],
        labels=["Lower", "Middle", "Upper"],
    )

    # ordinal codes of the buckets (used for the redundancy check only)
    for col in ["PriceBand", "DurationBucket", "RatingTier"]:
        df[col + "Code"] = df[col].cat.codes
    return df


# --------------------------------------------------------------------------- #
# 5. Redundancy pruning (target-independent -> no leakage)
# --------------------------------------------------------------------------- #
def correlation_prune(df: pd.DataFrame, candidates: list[str] = CANDIDATE_NUMERIC,
                      threshold: float = 0.90) -> tuple[list[str], pd.DataFrame]:
    """Greedy filter: keep a feature only if |corr| with every kept feature < threshold.

    Candidates are ordered so continuous variables are kept in preference to their
    bucketed / binary derivatives. Returns (kept, log_of_dropped).
    """
    corr = df[candidates].corr().abs()
    kept, log = [], []
    for col in candidates:
        clash = [k for k in kept if corr.loc[col, k] >= threshold]
        if clash:
            log.append({"dropped": col, "redundant_with": clash[0], "abs_corr": round(corr.loc[col, clash[0]], 3)})
        else:
            kept.append(col)
    return kept, pd.DataFrame(log, columns=["dropped", "redundant_with", "abs_corr"])


def build_course_table(path: Path | str = DATA_PATH) -> pd.DataFrame:
    raw = load_raw(path)
    return engineer_features(aggregate_to_course(raw))


def monthly_table(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Course x month enrollments & revenue (for the trend / forecast views)."""
    tx = merge_transactions(load_raw(path))
    tx["Month"] = tx["TransactionDate"].dt.to_period("M").dt.to_timestamp()
    return (
        tx.groupby(["Month", "CourseCategory", "CourseID"])
        .agg(Enrollments=("TransactionID", "count"), Revenue=("Amount", "sum"))
        .reset_index()
    )


if __name__ == "__main__":
    raw = load_raw()
    for name, d in raw.items():
        print(f"{name:13s} rows={len(d):6d}  missing={int(d.isna().sum().sum())}  dup_rows={int(d.duplicated().sum())}")
    table = build_course_table()
    kept, dropped = correlation_prune(table)
    print("\nCourse table:", table.shape)
    print("Kept numeric features:", kept)
    print("Dropped as redundant:\n", dropped.to_string(index=False))
    print(table[["Enrollments", "Revenue"]].describe().round(1))
