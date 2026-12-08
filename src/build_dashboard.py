"""Build the interactive heart disease dashboard (docs/index.html).

Run from the repository root after the pipeline and notebook 02:

    python src/heart_pipeline.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/02_risk_factor_analysis.ipynb
    python src/build_dashboard.py

The page is one static HTML file with the data embedded as JSON and
Plotly.js loaded from a CDN, so GitHub Pages can serve it from /docs.
Rates and confidence intervals are recalculated in the browser for
whatever filters are selected. Model results (odds ratios, ROC,
calibration) are read from outputs/tables/, which notebook 02 writes,
so the page always matches the notebook.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

import heart_pipeline as hp

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
OUT = ROOT / "docs" / "index.html"
TEMPLATE = Path(__file__).with_name("dashboard_template.html")

YES_NO = {0: "No", 1: "Yes"}


def columnar(df: pd.DataFrame) -> dict:
    out = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            out[col] = [None if pd.isna(v) else round(float(v), 4) for v in s]
        elif pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s):
            out[col] = [int(v) for v in s]
        else:
            out[col] = [str(v) for v in s]
    return out


def main() -> None:
    raw = hp.load_raw()
    df = hp.clean(raw)
    imp_cols = [c for c in df if c.startswith("imp_")]

    people = pd.DataFrame({
        "sex": df.sex,
        "age_group": df.age_group.astype(str),
        "bmi_category": df.bmi_category.astype(str),
        "bp_category": df.bp_category.astype(str),
        "smoking_status": df.smoking_status,
        "diabetes": df.diabetes.map(YES_NO),
        "prevalent_hyp": df.prevalent_hyp.map(YES_NO),
        "education": df.education.astype(str),
        "age": df.age, "sys_bp": df.sys_bp, "dia_bp": df.dia_bp, "glucose": df.glucose,
        "tot_chol": df.tot_chol, "bmi": df.bmi.round(2), "heart_rate": df.heart_rate,
        "cigs_per_day": df.cigs_per_day,
        "n_risk_factors": df.n_risk_factors,
        "outcome": df.outcome,
        "any_imputed": df[imp_cols].any(axis=1).astype(int),
    })

    ors = pd.read_csv(TABLES / "logistic_odds_ratios.csv")
    ors["model"] = ors["model"].str.extract(r"^(\w[\w ]*?) \(")[0]
    perf = pd.read_csv(TABLES / "model_performance.csv").set_index("metric")["value"]

    dq = pd.DataFrame({
        "variable": [c[4:] for c in imp_cols],
        "n_imputed": [int(df[c].sum()) for c in imp_cols],
    })
    flags = {c[5:]: int(df[c].sum()) for c in df if c.startswith("flag_")}
    dq["n_flagged"] = dq.variable.map(flags).fillna(0).astype(int)
    for c, n in flags.items():  # flagged variables that were not imputed (e.g. sys_bp)
        if n and c not in set(dq.variable):
            dq.loc[len(dq)] = [c, 0, n]

    payload = {
        "people": columnar(people),
        "order": {
            "sex": ["Female", "Male"],
            "age_group": hp.AGE_LABELS,
            "bmi_category": hp.BMI_LABELS,
            "bp_category": list(df.bp_category.cat.categories),
            "smoking_status": ["Non-smoker", "<20 cigs/day", "20+ cigs/day"],
            "diabetes": ["No", "Yes"],
            "prevalent_hyp": ["No", "Yes"],
            "education": hp.EDU_ORDER,
        },
        "oddsRatios": columnar(ors[["model", "predictor", "OR", "ci_low", "ci_high", "p"]]),
        "calibration": columnar(pd.read_csv(TABLES / "calibration_deciles.csv")),
        "roc": columnar(pd.read_csv(TABLES / "roc_curve_cv.csv").round(4)),
        "auc": {"cv": round(float(perf["AUC_cv"]), 3), "train": round(float(perf["AUC_training"]), 3)},
        "cvPred": columnar(pd.read_csv(TABLES / "cv_predictions.csv")),
        "coef": columnar(pd.read_csv(TABLES / "model_coefficients.csv")),
        "tests": columnar(pd.read_csv(TABLES / "model_assumption_tests.csv")),
        "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in
                   ["age", "cigs_per_day", "tot_chol", "sys_bp", "bmi", "heart_rate", "glucose"]},
        "dataQuality": columnar(dq),
        "n": int(len(df)),
        "nComplete": int(len(raw.dropna())),
        "built": date.today().isoformat(),
    }

    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
