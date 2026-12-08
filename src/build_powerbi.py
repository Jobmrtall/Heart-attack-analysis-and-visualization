"""Export Power BI-ready tables (star schema) from the cleaned data.

Run from the repository root after the pipeline and notebook 02:

    python src/heart_pipeline.py
    python src/build_powerbi.py

Writes to powerbi/data/:
    fact_participants.csv   one row per participant (the fact table)
    dim_age_group.csv       \
    dim_bmi_category.csv     |  category tables with a sort_order column,
    dim_bp_category.csv      |  so Power BI shows categories in a logical
    dim_education.csv        |  order instead of alphabetically
    dim_smoking.csv         /
    odds_ratios.csv         adjusted odds ratios from notebook 02
    data_quality.csv        imputed and flagged cell counts per variable

The column names here must match the build guide (powerbi/BUILD_GUIDE.md)
and the DAX measures (powerbi/measures.dax).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import heart_pipeline as hp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "powerbi" / "data"
ODDS = ROOT / "outputs" / "tables" / "logistic_odds_ratios.csv"

YES_NO = {0: "No", 1: "Yes"}


def dim(values: list[str], name: str) -> pd.DataFrame:
    return pd.DataFrame({name: values, "sort_order": range(1, len(values) + 1)})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = hp.clean(hp.load_raw())

    imp_cols = [c for c in df if c.startswith("imp_")]
    fact = pd.DataFrame({
        "participant_id": df.participant_id,
        "sex": df.sex,
        "age": df.age,
        "age_group": df.age_group.astype(str),
        "education": df.education.astype(str),
        "smoking_status": df.smoking_status,
        "cigs_per_day": df.cigs_per_day,
        "bp_meds": df.bp_meds.map(YES_NO),
        "prevalent_stroke": df.prevalent_stroke.map(YES_NO),
        "prevalent_hyp": df.prevalent_hyp.map(YES_NO),
        "diabetes": df.diabetes.map(YES_NO),
        "tot_chol": df.tot_chol,
        "sys_bp": df.sys_bp,
        "dia_bp": df.dia_bp,
        "bp_category": df.bp_category.astype(str),
        "bmi": df.bmi.round(2),
        "bmi_category": df.bmi_category.astype(str),
        "heart_rate": df.heart_rate,
        "glucose": df.glucose,
        "event": df.outcome,                          # 0/1, used by the DAX measures
        "event_label": df.outcome.map({0: "No event", 1: "Event"}),
        "any_imputed": df[imp_cols].any(axis=1).map({False: "No", True: "Yes"}),
    })
    fact.to_csv(OUT / "fact_participants.csv", index=False)

    dim(hp.AGE_LABELS, "age_group").to_csv(OUT / "dim_age_group.csv", index=False)
    dim(hp.BMI_LABELS, "bmi_category").to_csv(OUT / "dim_bmi_category.csv", index=False)
    dim(list(df.bp_category.cat.categories), "bp_category").to_csv(OUT / "dim_bp_category.csv", index=False)
    dim(hp.EDU_ORDER, "education").to_csv(OUT / "dim_education.csv", index=False)
    dim(["Non-smoker", "<20 cigs/day", "20+ cigs/day"], "smoking_status").to_csv(OUT / "dim_smoking.csv", index=False)

    # Every category in the fact table must exist in its dimension, or the relationships will break
    for col, f in [("age_group", "dim_age_group"), ("bmi_category", "dim_bmi_category"),
                   ("bp_category", "dim_bp_category"), ("education", "dim_education"),
                   ("smoking_status", "dim_smoking")]:
        missing = set(fact[col]) - set(pd.read_csv(OUT / f"{f}.csv")[col])
        if missing:
            raise ValueError(f"{col}: values missing from {f}.csv: {missing}")

    if ODDS.exists():
        ors = pd.read_csv(ODDS)
        ors["model"] = ors["model"].str.extract(r"^(\w[\w ]*?) \(")[0]
        ors["significant"] = ((ors.ci_low > 1) | (ors.ci_high < 1)).map({True: "CI excludes 1", False: "CI includes 1"})
        ors.round({"OR": 4, "ci_low": 4, "ci_high": 4}).to_csv(OUT / "odds_ratios.csv", index=False)
    else:
        print("Note: run notebooks/02_risk_factor_analysis.ipynb first to export odds ratios")

    raw = hp.load_raw().rename(columns=hp.RENAME)
    dq = pd.DataFrame({
        "variable": [c[4:] for c in imp_cols],
        "n_missing_raw": [int(raw[c[4:]].isna().sum()) for c in imp_cols],
        "n_imputed": [int(df[c].sum()) for c in imp_cols],
    })
    dq["pct_imputed"] = (dq.n_imputed / len(df) * 100).round(2)
    flags = {c[5:]: int(df[c].sum()) for c in df if c.startswith("flag_")}
    dq["n_flagged_implausible"] = dq.variable.map(flags).fillna(0).astype(int)
    dq.to_csv(OUT / "data_quality.csv", index=False)

    print(f"Wrote {len(list(OUT.glob('*.csv')))} tables to {OUT.relative_to(ROOT)}; fact rows: {len(fact):,}")


if __name__ == "__main__":
    main()
