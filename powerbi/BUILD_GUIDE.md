# Building the Power BI report

This folder has everything needed to build a three-page Power BI report:
**Overview**, **Adjusted risk factors** and **Data quality**.
The `.pbix` file is built by hand in Power BI Desktop (free, Windows), following the steps below.
It takes about 45–60 minutes the first time.

| File | Purpose |
|---|---|
| `data/fact_participants.csv` | One row per participant (4,238) |
| `data/dim_*.csv` | Category tables with `sort_order`, so groups appear in a logical order |
| `data/odds_ratios.csv` | Adjusted odds ratios from `notebooks/02_risk_factor_analysis.ipynb` |
| `data/data_quality.csv` | Missing / imputed / flagged counts per variable |
| `measures.dax` | All DAX measures, with comments and number formats |
| `heart_theme.json` | Colour theme matching the notebook figures |

Regenerate the data at any time with `python src/heart_pipeline.py && python src/build_powerbi.py`, then click **Refresh** in Power BI.

---

## 1. Load the data

1. **Home → Get data → Text/CSV**, and load each file in `powerbi/data/`. In the preview, click **Load**, not Transform.
2. Check the data types in **Table view**:
   - `fact_participants`: `participant_id`, `event` = Whole number; `age`, `cigs_per_day`, `tot_chol`, `sys_bp`, `dia_bp`, `bmi`, `heart_rate`, `glucose` = Decimal number; all others = Text.
   - `odds_ratios`: `OR`, `ci_low`, `ci_high`, `p` = Decimal number.
   - Every `sort_order` column = Whole number.
3. **View → Themes → Browse for themes** → choose `heart_theme.json`.

## 2. Model: relationships and sort order

In **Model view**, create these relationships (one-to-many, single direction, from the dimension to the fact table):

| From (one side) | To (many side) |
|---|---|
| `dim_age_group[age_group]` | `fact_participants[age_group]` |
| `dim_bmi_category[bmi_category]` | `fact_participants[bmi_category]` |
| `dim_bp_category[bp_category]` | `fact_participants[bp_category]` |
| `dim_education[education]` | `fact_participants[education]` |
| `dim_smoking[smoking_status]` | `fact_participants[smoking_status]` |

`odds_ratios` and `data_quality` are stand-alone tables with no relationships.

**Sort order:** in **Table view**, select each `dim_*` table's category column → **Column tools → Sort by column → `sort_order`**. Without this step, "Stage 2" sorts before "Elevated", and "<40" sorts after "60+".

**Hide** the `sort_order` columns, and the category columns in `fact_participants` that also exist in a dimension (right-click → Hide in report view). Then report authors always slice by the dimension tables.

## 3. Measures

1. **Home → Enter data** → name the table `_Measures` → **Load**.
2. Select `_Measures` → **New measure**, and paste each measure from `measures.dax` one at a time. Set the format given in its comment.
3. Delete the empty `Column1` in `_Measures`. It then shows at the top of the field list with a calculator icon.

**Check the numbers.** With no filters, these must match the notebooks exactly:
`Participants` = 4,238 · `Events` = 644 · `Event Rate` = 15.2% · CI = 14.1%–16.3%.
Filter `dim_bp_category` to Stage 2 and check: rate 23.4% (21.3%–25.6%).

## 4. Page 1: Overview

Canvas 1280 × 720. Title text box: *"Cardiovascular outcome by risk group (n = 4,238)"*.

1. **Slicers (top row):** `fact_participants[sex]`, `dim_age_group[age_group]`, `fact_participants[diabetes]`, `dim_smoking[smoking_status]`. Format each as a drop-down (Slicer settings → Style: Dropdown).
2. **Cards (second row):** `Participants`, `Events`, `Event Rate`, `Avg Systolic BP`, `% Stage 2 Hypertension`.
3. **Clustered column chart: rate by age group**
   - X-axis `dim_age_group[age_group]`, Y-axis `Event Rate`.
   - Analytics pane → **Error bars** → Upper bound `Event Rate CI High`, Lower bound `Event Rate CI Low`.
   - Analytics pane → **Constant line**: value = 0.152, label "Overall 15.2%". Or use an *Average line* of `Overall Event Rate`.
   - Tooltips: add `Event Rate with CI` and `Participants`.
4. Repeat step 3 for `dim_bp_category[bp_category]` and `dim_bmi_category[bmi_category]`. Three small charts side by side read better than one crowded chart.
5. **Matrix:** Rows `sex`, Columns `dim_age_group[age_group]`, Values `Event Rate`. Format → Cell elements → **Background colour** (gradient, from the theme's minimum to maximum). This shows how age and sex combine.

## 5. Page 2: Adjusted risk factors

These are the odds ratios from the multivariable logistic regression (notebook 02). They are pre-computed, because Power BI does not fit regression models.

1. **Slicer:** `odds_ratios[model]` → single select, default **Imputed**.
2. **Clustered bar chart (forest plot):**
   - Y-axis `odds_ratios[predictor]`, X-axis `OR` (set aggregation to *Don't summarize* or *Average*).
   - Sort by `OR`, descending.
   - Analytics → **Error bars**: Upper `ci_high`, Lower `ci_low`.
   - Analytics → **Constant line** on the X-axis at **1**, labelled "No association".
   - Legend / colour: `significant`. This colours the bars by whether the 95% CI excludes 1.
   - If your version offers **X-axis → Scale type: Log**, use it, because ratios should be shown on a log scale. If not, keep linear and note it in the subtitle.
3. **Text box** under the chart:
   > Odds ratios are adjusted for all variables shown. Units: age per 10 years, cigarettes per 10/day, systolic BP per 20 mmHg, glucose per 20 mg/dL, cholesterol per 40 mg/dL, BMI per 5 kg/m², heart rate per 10 bpm. These are associations, not causes. Cross-validated AUC = 0.73.

## 6. Page 3: Data quality

1. **Table:** `data_quality` (all columns).
2. **Card:** `% Rows With Imputed Value`.
3. **Text box:**
   > No values were clipped. Missing values were imputed by documented rules (see `src/heart_pipeline.py`). Clinically implausible values are flagged, not removed: one cholesterol value (696 mg/dL) and one systolic BP value (295 mmHg). The complete-case analysis (n = 3,656) gives the same main findings.

## 7. Save and commit (use a branch, like the rest of the repo)

```bash
git checkout -b feat/powerbi-report
# Save the report as powerbi/heart_analysis.pbix
# Export page images: File > Export > Export to PDF, or take screenshots,
# and save them as powerbi/screenshots/overview.png etc.
git add powerbi/heart_analysis.pbix powerbi/screenshots/
git commit -m "feat(powerbi): add three-page heart risk report"
git push -u origin feat/powerbi-report
# Open a pull request on GitHub, review the diff, then merge it
```

Then add the overview screenshot to the main `README.md`, under "Power BI report".

### Optional: publish

With a free Power BI account you can **Publish** to your workspace. Do **not** use *Publish to web* unless you are sure the data may be public. This dataset is a public teaching dataset, but apply the same rule to every dataset.
