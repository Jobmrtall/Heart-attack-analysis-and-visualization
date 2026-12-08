"""Reproducible cleaning pipeline for the heart disease dataset.

Run from the repository root:

    python src/heart_pipeline.py

Input : data/raw/heart_disease.csv (unchanged)
Output: data/processed/heart_clean.csv
        data/processed/heart_complete_case.csv
        outputs/tables/missingness.csv

Design decisions (see README for the reasoning):
* No IQR clipping. Values such as a systolic BP of 295 mmHg or glucose of
  394 mg/dL are extreme but clinically possible (hypertensive crisis,
  uncontrolled diabetes), and they are informative about risk. Values are
  checked against clinical plausibility ranges and flagged, not changed.
* Missing values are imputed only where there is a defensible rule, and every
  imputed cell is marked with an `imp_*` column:
    - cigs_per_day = 0 for non-smokers (logical rule)
    - glucose = median within diabetes status (diabetics have much higher
      glucose, so a single overall median would be biased)
    - other numeric gaps (<2%) = overall median
    - bp_meds missing = 0 (the most common value; 1.3% of rows)
    - education missing = "unknown" (kept as its own category)
  A complete-case file is also written for sensitivity analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "heart_disease.csv"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"

RENAME = {
    "Gender": "sex", "age": "age", "education": "education",
    "currentSmoker": "current_smoker", "cigsPerDay": "cigs_per_day",
    "BPMeds": "bp_meds", "prevalentStroke": "prevalent_stroke",
    "prevalentHyp": "prevalent_hyp", "diabetes": "diabetes",
    "totChol": "tot_chol", "sysBP": "sys_bp", "diaBP": "dia_bp",
    "BMI": "bmi", "heartRate": "heart_rate", "glucose": "glucose",
    "Heart_ stroke": "outcome",
}

# Generous physiological ranges: values outside are flagged for review, not removed
PLAUSIBLE = {
    "age": (18, 100), "cigs_per_day": (0, 80), "tot_chol": (100, 600),
    "sys_bp": (80, 260), "dia_bp": (40, 150), "bmi": (14, 60),
    "heart_rate": (35, 150), "glucose": (40, 400),
}

EDU_ORDER = ["uneducated", "primaryschool", "graduate", "postgraduate", "unknown"]
BMI_BINS = [0, 18.5, 25, 30, np.inf]
BMI_LABELS = ["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)", "Obese (30+)"]
AGE_BINS = [0, 40, 50, 60, np.inf]
AGE_LABELS = ["<40", "40-49", "50-59", "60+"]

RISK_FACTORS = {
    "age_60plus": lambda d: d["age"] >= 60,
    "male": lambda d: d["sex"] == "Male",
    "smoker": lambda d: d["current_smoker"] == 1,
    "sbp_140plus": lambda d: d["sys_bp"] >= 140,
    "diabetes": lambda d: d["diabetes"] == 1,
    "chol_240plus": lambda d: d["tot_chol"] >= 240,
    "bmi_30plus": lambda d: d["bmi"] >= 30,
}


def load_raw(path: Path = RAW) -> pd.DataFrame:
    return pd.read_csv(path)


def missingness(raw: pd.DataFrame) -> pd.DataFrame:
    return (raw.isna().sum().rename("n_missing").to_frame()
            .assign(pct_missing=lambda d: (d.n_missing / len(raw) * 100).round(1))
            .rename_axis("column").reset_index()
            .sort_values("n_missing", ascending=False))


def _yes_no(s: pd.Series) -> pd.Series:
    """Map yes/no in any letter case to 1/0. Raises an error on unexpected values."""
    mapped = s.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if mapped.isna().any():
        raise ValueError(f"Unexpected values in {s.name}: {s[mapped.isna()].unique()}")
    return mapped.astype(int)


def bp_category(sys_bp: pd.Series, dia_bp: pd.Series) -> pd.Series:
    """2017 ACC/AHA blood pressure categories."""
    cat = np.select(
        [(sys_bp >= 140) | (dia_bp >= 90),
         (sys_bp >= 130) | (dia_bp >= 80),
         (sys_bp >= 120) & (dia_bp < 80)],
        ["Stage 2 (>=140/90)", "Stage 1 (130-139/80-89)", "Elevated (120-129/<80)"],
        default="Normal (<120/80)",
    )
    order = ["Normal (<120/80)", "Elevated (120-129/<80)", "Stage 1 (130-139/80-89)", "Stage 2 (>=140/90)"]
    return pd.Categorical(cat, categories=order, ordered=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    missing_cols = set(RENAME) - set(raw.columns)
    if missing_cols:
        raise KeyError(f"Expected columns not found: {sorted(missing_cols)}")
    df = raw.rename(columns=RENAME).copy()

    # Fix inconsistent yes/no coding ('yes'/'No' in the outcome, 'yes'/'no' elsewhere)
    df["outcome"] = _yes_no(df["outcome"])
    df["prevalent_stroke"] = _yes_no(df["prevalent_stroke"])
    df.insert(0, "participant_id", np.arange(1, len(df) + 1))

    # ---- imputation, with a flag column for every imputed variable ----
    df["imp_cigs_per_day"] = df["cigs_per_day"].isna()
    df.loc[df.cigs_per_day.isna() & (df.current_smoker == 0), "cigs_per_day"] = 0
    smoker_median = df.loc[df.current_smoker == 1, "cigs_per_day"].median()
    df["cigs_per_day"] = df["cigs_per_day"].fillna(smoker_median)

    df["imp_glucose"] = df["glucose"].isna()
    df["glucose"] = df["glucose"].fillna(df.groupby("diabetes")["glucose"].transform("median"))

    for col in ["tot_chol", "bmi", "heart_rate"]:
        df[f"imp_{col}"] = df[col].isna()
        df[col] = df[col].fillna(df[col].median())

    df["imp_bp_meds"] = df["bp_meds"].isna()
    df["bp_meds"] = df["bp_meds"].fillna(0).astype(int)

    df["imp_education"] = df["education"].isna()
    df["education"] = pd.Categorical(df["education"].fillna("unknown"), categories=EDU_ORDER, ordered=True)

    # ---- plausibility flags (no values changed) ----
    for col, (lo, hi) in PLAUSIBLE.items():
        df[f"flag_{col}"] = (df[col] < lo) | (df[col] > hi)
    bad_bp = df.dia_bp >= df.sys_bp
    if bad_bp.any():
        raise ValueError(f"{bad_bp.sum()} rows with diastolic >= systolic BP")

    # ---- derived categories ----
    df["bmi_category"] = pd.cut(df["bmi"], BMI_BINS, labels=BMI_LABELS, right=False)
    df["age_group"] = pd.cut(df["age"], AGE_BINS, labels=AGE_LABELS, right=False)
    df["bp_category"] = bp_category(df["sys_bp"], df["dia_bp"])
    df["smoking_status"] = np.select(
        [df.current_smoker == 0, df.cigs_per_day < 20], ["Non-smoker", "<20 cigs/day"], "20+ cigs/day")
    df["tachycardia"] = (df["heart_rate"] > 100).astype(int)
    df["sex_male"] = (df["sex"] == "Male").astype(int)

    # Simple count of common risk factors. Thresholds are standard clinical
    # cut-offs, but this is a descriptive count, not a validated risk score.
    for name, flag in RISK_FACTORS.items():
        df[f"rf_{name}"] = flag(df).astype(int)
    df["n_risk_factors"] = df[[f"rf_{n}" for n in RISK_FACTORS]].sum(axis=1)

    if df[["age", "sys_bp", "dia_bp", "outcome"]].isna().any().any():
        raise ValueError("Unexpected missing values after cleaning")
    return df


def complete_case(raw: pd.DataFrame) -> pd.DataFrame:
    """Rows with no missing values in the raw data, cleaned the same way."""
    cc = clean(raw.dropna())
    return cc.drop(columns=[c for c in cc.columns if c.startswith("imp_")])


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    missingness(raw).to_csv(TABLES / "missingness.csv", index=False)

    df = clean(raw)
    df.to_csv(PROCESSED / "heart_clean.csv", index=False)
    cc = complete_case(raw)
    cc.to_csv(PROCESSED / "heart_complete_case.csv", index=False)

    print(f"Participants: {len(df):,} | events: {df.outcome.sum()} ({df.outcome.mean():.1%})")
    print(f"Complete cases: {len(cc):,} ({len(cc) / len(df):.1%})")
    print("Imputed cells:", {c[4:]: int(df[c].sum()) for c in df if c.startswith("imp_")})
    print("Plausibility flags:", {c[5:]: int(df[c].sum()) for c in df if c.startswith("flag_") and df[c].any()})


if __name__ == "__main__":
    main()
