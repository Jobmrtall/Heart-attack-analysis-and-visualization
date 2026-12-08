"""Build the in-depth heart disease report (docs/report.html).

Run from the repository root after the pipeline and notebooks:

    python src/heart_pipeline.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
    python src/build_report.py

The report is the long-form companion to the dashboard (docs/index.html).
Every number in its text is calculated here from the cleaned data and
outputs/tables/, so the text and the figures always agree.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, precision_recall_curve

import heart_pipeline as hp
from report_shell import GRID, MUTED, SEQ, Report

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs" / "tables"
OUT = ROOT / "docs" / "report.html"
REPO = "https://github.com/Jobmrtall/Heart-attack-analysis-and-visualization"

BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
OC = {0: BLUE, 1: ORANGE}
OL = {0: "No event", 1: "Event"}
LAB = {"age": "Age (years)", "sys_bp": "Systolic BP (mmHg)", "dia_bp": "Diastolic BP (mmHg)", "glucose": "Glucose (mg/dL)",
       "tot_chol": "Total cholesterol (mg/dL)", "bmi": "BMI (kg/m²)", "heart_rate": "Heart rate (bpm)", "cigs_per_day": "Cigarettes per day"}
CONT = list(LAB)
SHORT = {"age": "age", "sys_bp": "systolic BP", "dia_bp": "diastolic BP", "glucose": "glucose", "tot_chol": "total cholesterol",
         "bmi": "BMI", "heart_rate": "heart rate", "cigs_per_day": "cigarettes per day"}


def rgba(h: str, a: float) -> str:
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def p1(x):
    return f"{x:.1f}%"


def main() -> None:
    raw = hp.load_raw()
    df = hp.clean(raw)
    n, ev = len(df), int(df.outcome.sum())
    overall = ev / n * 100
    t1 = pd.read_csv(T / "table1_by_outcome.csv")
    ors = pd.read_csv(T / "logistic_odds_ratios.csv")
    ors["model"] = ors.model.str.extract(r"^(\w[\w ]*?) \(")[0]
    perf = pd.read_csv(T / "model_performance.csv").set_index("metric").value
    cal = pd.read_csv(T / "calibration_deciles.csv")
    roc = pd.read_csv(T / "roc_curve_cv.csv")
    cvp = pd.read_csv(T / "cv_predictions.csv")
    coef = pd.read_csv(T / "model_coefficients.csv").set_index("term")
    tests = pd.read_csv(T / "model_assumption_tests.csv")
    dose = pd.read_csv(T / "dose_response.csv")
    rfc = pd.read_csv(T / "risk_factor_count.csv")
    rates = pd.read_csv(T / "outcome_rates_by_group.csv")
    iqr = pd.read_csv(T / "iqr_outliers_vs_outcome.csv")
    thr = pd.read_csv(T / "threshold_tradeoff.csv")
    cc_n = len(raw.dropna())

    rep = Report(
        title="Heart Disease Risk Factors in 4,238 Adults: An In-Depth Analysis",
        subtitle="Data cleaning, exploratory analysis, multivariable modelling and model evaluation",
        author="Eyob Mulugeta", date=date.today().isoformat(),
        links=[("◀ Interactive dashboard", "index.html"), ("Code on GitHub", REPO), ("Notebooks", f"{REPO}/tree/main/notebooks")],
        footer="Built by <code>src/build_report.py</code> from the data in this repository. Figures are interactive: hover for values, "
               "click legend items to hide series, drag to zoom, double-click to reset.")

    imp = ors[ors.model == "Imputed"].set_index("predictor")
    # ------------------------------------------------------------------ summary
    age_r = rates[rates.variable == "Age group"].set_index("group")["rate_%"]
    bp_r = rates[rates.variable == "Blood pressure (ACC/AHA)"].set_index("group")["rate_%"]
    s = rep.section("Summary")
    s.text(f"""This report analyses **{n:,} adults**, of whom **{ev} ({overall:.1f}%)** had the cardiovascular outcome. It looks at who
has the outcome, how risk changes along each measurement, which factors remain important after adjusting for the others, and how well
a simple model separates people with and without the outcome. The [interactive dashboard](index.html) lets you filter the data
yourself; this report explains the methods and findings in depth.""")
    s.stats([
        ("Participants", f"{n:,}", f"{ev} events ({overall:.1f}%)"),
        ("Rate, age 60+", p1(age_r["60+"]), f"vs {p1(age_r['<40'])} under 40"),
        ("Rate, Stage 2 hypertension", p1(bp_r["Stage 2 (>=140/90)"]), f"vs {p1(bp_r['Normal (<120/80)'])} with normal BP"),
        ("Model AUC", f"{perf['AUC_cv']:.2f}", "5-fold cross-validated"),
        ("Complete cases", f"{cc_n:,}", "sensitivity analysis"),
    ])
    s.findings([
        f"Adjusted for everything else, the strongest associations are age (OR {imp.loc['Age (per 10 y)'].OR:.2f} per 10 years), male sex "
        f"({imp.loc['Male sex'].OR:.2f}), systolic BP ({imp.loc['Systolic BP (per 20 mmHg)'].OR:.2f} per 20 mmHg), cigarettes "
        f"({imp.loc['Cigarettes (per 10/day)'].OR:.2f} per 10/day) and glucose ({imp.loc['Glucose (per 20 mg/dL)'].OR:.2f} per 20 mg/dL).",
        f"Diabetes adds little once glucose is in the model (OR {imp.loc['Diabetes'].OR:.2f}, 95% CI {imp.loc['Diabetes'].ci_low:.2f}–{imp.loc['Diabetes'].ci_high:.2f}).",
        f"Risk factors add up: the rate goes from {rfc['rate_%'].iloc[0]:.0f}% with none of seven common factors to {rfc['rate_%'].iloc[-1]:.0f}% with five or more.",
        f"Participants above the IQR fence for systolic BP had the outcome {iqr.set_index('variable').loc['sys_bp', 'outcome_rate_above_%']:.0f}% of the time "
        f"(vs {iqr.set_index('variable').loc['sys_bp', 'outcome_rate_rest_%']:.0f}%), which is why outliers were kept, not clipped.",
        f"The model's cross-validated AUC is {perf['AUC_cv']:.2f}, and its predicted risks are well calibrated.",
    ])
    s.note("The outcome column is labelled `Heart_ stroke`, but the dataset matches the Framingham teaching data, where the outcome is "
           "10-year coronary heart disease. All results are associations in observational data, not causes.")

    # ------------------------------------------------------------------ data
    s = rep.section("Data and methods")
    dic = pd.DataFrame([
        ("sex", "Male / Female", "Demographic"), ("age", "years", "Demographic"), ("education", "4 levels + unknown", "Demographic"),
        ("current_smoker", "0/1", "Behaviour"), ("cigs_per_day", "count", "Behaviour"), ("bp_meds", "0/1", "Medical history"),
        ("prevalent_stroke", "0/1", "Medical history"), ("prevalent_hyp", "0/1", "Medical history"), ("diabetes", "0/1", "Medical history"),
        ("tot_chol", "mg/dL", "Measurement"), ("sys_bp", "mmHg", "Measurement"), ("dia_bp", "mmHg", "Measurement"),
        ("bmi", "kg/m²", "Measurement"), ("heart_rate", "bpm", "Measurement"), ("glucose", "mg/dL", "Measurement"),
        ("outcome", "0/1", "Outcome")], columns=["Variable", "Unit / coding", "Group"])
    miss = raw.rename(columns=hp.RENAME).isna().sum()
    dic["Missing (raw)"] = dic.Variable.map(miss).fillna(0).astype(int)
    s.table(dic, caption="Variables after cleaning, with the number of missing values in the raw file.")
    s.text("""**Pipeline** (`src/heart_pipeline.py`):
- Rename columns, and normalise the inconsistent yes/No/no coding (the pipeline stops on unexpected values)
- Impute only with documented rules, and mark every imputed cell (`imp_*`): smokers' median for cigarettes per day, median glucose within diabetes status, overall median for the few other gaps
- Check values against clinical plausibility ranges, and **flag** them rather than clip
- Derive BMI categories, ACC/AHA blood-pressure stages, age groups, smoking intensity and a risk factor count""")
    m = (miss[miss > 0] / n * 100).sort_values()
    f = go.Figure(go.Bar(x=m.values, y=m.index, orientation="h", marker_color=[RED if v > 5 else BLUE for v in m.values],
                         text=[f"{v:.1f}%" for v in m.values], textposition="outside", hovertemplate="%{y}: %{x:.1f}% missing<extra></extra>"))
    f.update_layout(xaxis=dict(title="% of participants missing", range=[0, m.max() * 1.2]), margin=dict(l=110))
    s.fig(f, "Missing values in the raw data. Only glucose has more than 5% missing.", height=320, chart_type="horizontal bar")

    # ------------------------------------------------------------------ cohort
    s = rep.section("Who is in the cohort")
    f = go.Figure()
    for sx, col in [("Female", PINK), ("Male", BLUE)]:
        f.add_trace(go.Histogram(x=df[df.sex == sx].age, name=sx, marker_color=rgba(col, 0.65), xbins=dict(start=30, end=72, size=2),
                                 marker_line=dict(color="white", width=1)))
    f.update_layout(barmode="overlay", xaxis_title="Age (years)", yaxis_title="Participants", legend=dict(x=0.85, y=0.98))
    s.fig(f, f"Age distribution by sex ({(df.sex == 'Female').mean() * 100:.0f}% women). Ages run from {df.age.min()} to {df.age.max()}.",
          height=360, chart_type="overlaid histogram")
    sb = df.assign(Outcome=df.outcome.map(OL), Sex=df.sex, Age=df.age_group.astype(str)).groupby(["Sex", "Age", "Outcome"]).size().rename("n").reset_index()
    f = px.sunburst(sb, path=["Sex", "Age", "Outcome"], values="n", color="Outcome",
                    color_discrete_map={"(?)": "#dddddd", "Event": ORANGE, "No event": rgba(BLUE, 0.35)})
    f.update_traces(hovertemplate="%{id}<br>%{value} people (%{percentParent:.1%} of the ring inside)<extra></extra>", insidetextorientation="radial")
    f.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    s.fig(f, "Sunburst: sex (inner ring) → age group → outcome (outer ring). The orange slices grow with age and are larger for men. Click a segment to zoom.",
          height=520, chart_type="sunburst")
    edu = df.education.value_counts().reindex(hp.EDU_ORDER)
    smk = df.smoking_status.value_counts().reindex(["Non-smoker", "<20 cigs/day", "20+ cigs/day"])
    f = make_subplots(rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "domain"}]], subplot_titles=("Education", "Smoking"))
    f.add_trace(go.Pie(labels=edu.index, values=edu.values, hole=0.55, marker=dict(colors=[BLUE, AQUA, YELLOW, VIOLET, "#bbbbbb"]), sort=False), 1, 1)
    f.add_trace(go.Pie(labels=smk.index, values=smk.values, hole=0.55, marker=dict(colors=[GREEN, YELLOW, RED]), sort=False), 1, 2)
    f.update_traces(textinfo="percent", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>")
    f.update_layout(legend=dict(orientation="h", y=-0.1))
    s.fig(f, f"Donut charts of education and smoking. {smk.iloc[1:].sum() / n * 100:.0f}% of participants smoke.", height=380, chart_type="donut charts")

    # ------------------------------------------------------------------ distributions
    s = rep.section("Measurements: people with vs without the outcome")
    f = make_subplots(rows=2, cols=4, subplot_titles=[LAB[c] for c in CONT], vertical_spacing=0.14)
    for k, c in enumerate(CONT):
        r, cc = k // 4 + 1, k % 4 + 1
        for o, side in [(0, "negative"), (1, "positive")]:
            f.add_trace(go.Violin(x=[" "] * int((df.outcome == o).sum()), y=df.loc[df.outcome == o, c], side=side, name=OL[o], legendgroup=OL[o],
                                  showlegend=k == 0, line_color=OC[o], fillcolor=rgba(OC[o], 0.45), spanmode="hard", points=False,
                                  meanline=dict(visible=True), hoverinfo="y"), r, cc)
    f.update_layout(violingap=0, violinmode="overlay", legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))
    s.fig(f, "Split violins: the left half of each shape is people without the outcome, the right half people with it. Lines show the means.",
          height=600, chart_type="split violins")
    t1c = t1[t1.level == "median (IQR)"].set_index("variable")
    s.findings([f"People with the outcome were older (median {t1c.loc['age'].iloc[2].split(' ')[0]} vs {t1c.loc['age'].iloc[1].split(' ')[0]} years) and had higher "
                f"systolic BP (median {t1c.loc['sys_bp'].iloc[2].split(' ')[0]} vs {t1c.loc['sys_bp'].iloc[1].split(' ')[0]} mmHg).",
                "The glucose medians are the same, but people with the outcome have a longer upper tail, which matches the threshold pattern below.",
                "Heart rate looks almost identical in the two groups."])

    s = rep.section("Outliers carry signal", level=3)
    f = go.Figure([go.Bar(x=iqr.variable, y=iqr["outcome_rate_above_%"], name="Above the IQR upper fence", marker_color=RED,
                          customdata=iqr.n_above, hovertemplate="%{x}: %{y:.1f}% (n = %{customdata})<extra>above fence</extra>"),
                   go.Bar(x=iqr.variable, y=iqr["outcome_rate_rest_%"], name="Everyone else", marker_color="#bbbbbb",
                          hovertemplate="%{x}: %{y:.1f}%<extra>everyone else</extra>")])
    f.update_layout(barmode="group", yaxis=dict(title="Outcome rate (%)"), legend=dict(orientation="h", y=1.1))
    s.fig(f, "Outcome rate among participants whose value is above the 1.5 × IQR upper fence, compared with everyone else. Clipping these values "
             "would have hidden the highest-risk people.", height=380, chart_type="grouped bar")

    # ------------------------------------------------------------------ group rates
    s = rep.section("Outcome rates by group")
    groups = list(dict.fromkeys(rates.variable))
    f = make_subplots(rows=len(groups), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                      row_heights=[(rates.variable == g).sum() for g in groups], subplot_titles=groups)
    for k, g in enumerate(groups, start=1):
        d = rates[rates.variable == g]
        lbl = d.group.replace({"0": "No", "1": "Yes"})
        f.add_trace(go.Scatter(x=d["rate_%"], y=[f"{a} (n={b})" for a, b in zip(lbl, d.n)], mode="markers", marker=dict(size=9, color=BLUE),
                               error_x=dict(type="data", symmetric=False, array=d["ci_high_%"] - d["rate_%"], arrayminus=d["rate_%"] - d["ci_low_%"], color=BLUE),
                               showlegend=False, hovertemplate="%{y}: %{x:.1f}%<extra></extra>"), k, 1)
        f.add_vline(x=overall, line_dash="dash", line_color=MUTED, row=k, col=1)
        f.update_yaxes(autorange="reversed", row=k, col=1)
    f.update_xaxes(title_text="Outcome rate, % (95% Wilson CI); dashed = whole cohort", row=len(groups), col=1)
    f.update_layout(margin=dict(l=200))
    for a in f.layout.annotations:
        a.update(x=0, xanchor="left", font=dict(size=12))
    s.fig(f, "Unadjusted outcome rates for each group, with 95% confidence intervals.", height=820, chart_type="dot plot with CIs")
    hm = df.groupby(["sex", "age_group"], observed=True).outcome.agg(["mean", "size"]).reset_index()
    z = hm.pivot(index="sex", columns="age_group", values="mean") * 100
    nn = hm.pivot(index="sex", columns="age_group", values="size")
    f = go.Figure(go.Heatmap(z=z.values, x=[str(c) for c in z.columns], y=z.index, colorscale=SEQ, colorbar=dict(title="%"),
                             text=[[f"{v:.1f}%<br>n={k}" for v, k in zip(r1, r2)] for r1, r2 in zip(z.values, nn.values)], texttemplate="%{text}",
                             hovertemplate="%{y}, %{x}: %{z:.1f}%<extra></extra>"))
    f.update_layout(xaxis_title="Age group", margin=dict(l=80))
    s.fig(f, "Outcome rate by age group and sex.", height=300, chart_type="annotated heatmap")
    men_higher = bool((z.loc["Male"] > z.loc["Female"]).all())
    s.findings([("Men have a higher rate than women in every age group." if men_higher else "Men and women differ by age group.") +
                f" The rate rises with age in both sexes: women {z.loc['Female', '<40']:.0f}% → {z.loc['Female', '60+']:.0f}%, "
                f"men {z.loc['Male', '<40']:.0f}% → {z.loc['Male', '60+']:.0f}% from under 40 to 60+.",
                f"The highest rate is in men aged 60+ ({z.loc['Male', '60+']:.0f}%), and the lowest in women under 40 ({z.loc['Female', '<40']:.0f}%)."])

    s = rep.section("How people flow from smoking and blood pressure to the outcome", level=3)
    fl = df.assign(o=df.outcome.map(OL)).groupby(["smoking_status", "bp_category", "o"], observed=True).size().rename("n").reset_index()
    smk_l = ["Non-smoker", "<20 cigs/day", "20+ cigs/day"]
    bp_l = list(df.bp_category.cat.categories)
    out_l = ["No event", "Event"]
    nodes = smk_l + bp_l + out_l
    idx = {k: i for i, k in enumerate(nodes)}
    a = fl.groupby(["smoking_status", "bp_category"], observed=True).n.sum().reset_index()
    b = fl.groupby(["bp_category", "o"], observed=True).n.sum().reset_index()
    src = [idx[x] for x in a.smoking_status] + [idx[x] for x in b.bp_category]
    tgt = [idx[x] for x in a.bp_category] + [idx[x] for x in b.o]
    val = list(a.n) + list(b.n)
    lcol = [rgba("#999999", 0.25)] * len(a) + [rgba(ORANGE if o == "Event" else BLUE, 0.35) for o in b.o]
    f = go.Figure(go.Sankey(node=dict(label=nodes, pad=14, thickness=16, color=[GREEN, YELLOW, RED] + [AQUA, YELLOW, ORANGE, RED] + [BLUE, ORANGE]),
                            link=dict(source=src, target=tgt, value=val, color=lcol)))
    f.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    s.fig(f, "Sankey diagram: participants flow from smoking status (left) through blood-pressure stage (middle) to the outcome (right). "
             "The orange flows show how much of each BP stage ends in an event.", height=460, chart_type="Sankey diagram")

    # ------------------------------------------------------------------ dose response
    s = rep.section("Dose-response: gradients and thresholds")
    vars_ = list(dict.fromkeys(dose.variable))
    f = make_subplots(rows=2, cols=4, subplot_titles=vars_, shared_yaxes=True, vertical_spacing=0.22)
    for k, v in enumerate(vars_):
        d = dose[dose.variable == v]
        r, c = k // 4 + 1, k % 4 + 1
        f.add_trace(go.Scatter(x=d.group, y=d["rate_%"], mode="lines+markers", line=dict(color=BLUE), marker=dict(size=7), showlegend=False,
                               error_y=dict(type="data", symmetric=False, array=d["ci_high_%"] - d["rate_%"], arrayminus=d["rate_%"] - d["ci_low_%"], color=BLUE),
                               customdata=d.n, hovertemplate=f"{v} %{{x}}: %{{y:.1f}}% (n=%{{customdata}})<extra></extra>"), r, c)
        f.add_hline(y=overall, line_dash="dot", line_color=MUTED, row=r, col=c)
    f.update_xaxes(tickangle=-35, tickfont=dict(size=9), type="category")
    f.update_yaxes(title_text="Outcome rate (%)", col=1)
    s.fig(f, "Outcome rate across fifths of each measurement (fixed bands for cigarettes), with 95% CIs. The dotted line is the cohort rate.",
          height=560, chart_type="small-multiple lines")
    dd = dose.set_index(["variable", "fifth"])["rate_%"]
    s.findings([f"Systolic BP: {dd['Systolic BP', 1]:.0f}% → {dd['Systolic BP', 5]:.0f}%, and age: {dd['Age', 1]:.0f}% → {dd['Age', 5]:.0f}%, from the lowest to the highest fifth. Both are steady gradients.",
                f"Glucose stays at {dose[(dose.variable == 'Glucose') & (dose.fifth < 5)]['rate_%'].min():.0f}–{dose[(dose.variable == 'Glucose') & (dose.fifth < 5)]['rate_%'].max():.0f}% "
                f"until the top fifth ({dd['Glucose', 5]:.0f}%), which looks like a threshold.",
                f"Heart rate is flat ({dose[dose.variable == 'Heart rate']['rate_%'].min():.0f}–{dose[dose.variable == 'Heart rate']['rate_%'].max():.0f}%)."])

    s = rep.section("Risk factors add up", level=3)
    f = go.Figure(go.Bar(x=rfc.group.astype(str), y=rfc["rate_%"], marker_color=[rgba(BLUE, 0.4 + 0.12 * i) for i in range(len(rfc))],
                         error_y=dict(type="data", symmetric=False, array=rfc["ci_high_%"] - rfc["rate_%"], arrayminus=rfc["rate_%"] - rfc["ci_low_%"], color=MUTED),
                         text=[f"n={k}" for k in rfc.n], textposition="inside", insidetextanchor="start", textfont=dict(color="white"),
                         hovertemplate="%{x} risk factors: %{y:.1f}%<extra></extra>"))
    f.add_hline(y=overall, line_dash="dash", line_color=MUTED, annotation_text=f"cohort {overall:.1f}%", annotation_position="top left")
    f.update_layout(xaxis=dict(title="Number of risk factors (age ≥ 60, male, smoker, SBP ≥ 140, diabetes, cholesterol ≥ 240, BMI ≥ 30)", type="category"),
                    yaxis_title="Outcome rate (%)")
    s.fig(f, "Outcome rate by number of common risk factors, with 95% CIs.", height=400, chart_type="bar with CIs")

    # ------------------------------------------------------------------ relationships
    s = rep.section("How the measurements relate to each other")
    num = ["outcome", "age", "sex_male", "cigs_per_day", "bp_meds", "prevalent_stroke", "prevalent_hyp", "diabetes", "tot_chol", "sys_bp", "dia_bp", "bmi", "heart_rate", "glucose"]
    r = df[num].corr()
    mask = np.triu(np.ones_like(r, dtype=bool), k=1)
    zz = r.where(~mask)
    f = go.Figure(go.Heatmap(z=zz.values, x=num, y=num, colorscale=[[0, RED], [0.5, "#f4f4f1"], [1, BLUE]], zmin=-1, zmax=1,
                             text=[["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in zz.values], texttemplate="%{text}", textfont=dict(size=9), colorbar=dict(title="r"),
                             hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>"))
    f.update_layout(yaxis=dict(autorange="reversed"), margin=dict(l=120, b=110), xaxis=dict(tickangle=-45))
    s.fig(f, "Correlation matrix (phi, point-biserial or Pearson, all equivalent to Pearson's r on 0/1-coded data). Lower triangle only.",
          height=600, chart_type="correlation heatmap")
    samp = df.sample(1200, random_state=7).assign(Outcome=lambda d: d.outcome.map(OL))
    f = px.scatter_matrix(samp, dimensions=["age", "sys_bp", "glucose", "bmi", "tot_chol"], color="Outcome",
                          color_discrete_map={"No event": rgba(BLUE, 0.45), "Event": ORANGE}, labels={c: LAB[c].split(" (")[0] for c in CONT})
    f.update_traces(diagonal_visible=False, showupperhalf=False, marker=dict(size=3.5))
    f.update_layout(legend=dict(orientation="h", y=1.05))
    sp = df[["age", "sys_bp", "glucose", "bmi", "tot_chol"]].corr().where(lambda m: np.triu(np.ones(m.shape, bool), 1)).stack()
    a_, b_ = sp.abs().idxmax()
    s.fig(f, f"Scatter-plot matrix for a random sample of 1,200 participants. The strongest pair is {SHORT[a_]} with "
             f"{SHORT[b_]} (r = {sp.loc[(a_, b_)]:.2f}, all participants); the other pairs are weaker.",
          height=640, chart_type="scatter-plot matrix")
    f = go.Figure()
    for o in [0, 1]:
        d = df[df.outcome == o]
        f.add_trace(go.Histogram2dContour(x=d.age, y=d.sys_bp, name=OL[o], colorscale=[[0, "rgba(0,0,0,0)"], [1, OC[o]]], showscale=False,
                                          contours=dict(coloring="lines"), line=dict(width=1.6), ncontours=8, histnorm="probability density"))
    f.update_layout(xaxis_title="Age (years)", yaxis_title="Systolic BP (mmHg)", showlegend=True, legend=dict(x=0.02, y=0.98))
    s.fig(f, "Density contours of age against systolic BP: blue = no event, orange = event. The event group sits higher and to the right.",
          height=440, chart_type="2D density contours")
    s3 = df.sample(1500, random_state=3).assign(Outcome=lambda d: d.outcome.map(OL))
    f = px.scatter_3d(s3, x="age", y="sys_bp", z="glucose", color="Outcome", color_discrete_map={"No event": BLUE, "Event": ORANGE},
                      labels={"age": "Age", "sys_bp": "Systolic BP", "glucose": "Glucose"}, opacity=0.6)
    f.update_traces(marker=dict(size=3))
    f.update_layout(margin=dict(l=0, r=0, t=10, b=0), scene=dict(xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID), zaxis=dict(gridcolor=GRID)),
                    legend=dict(orientation="h", y=1.02))
    s.fig(f, "3D scatter of age, systolic BP and glucose for a random sample of 1,500 participants. Drag to rotate.", height=560, chart_type="3D scatter")

    s = rep.section("Profiles of people with and without the outcome", level=3)
    prof = ["age", "sys_bp", "dia_bp", "glucose", "tot_chol", "bmi", "heart_rate", "cigs_per_day"]
    z = (df[prof] - df[prof].mean()) / df[prof].std()
    zm = z.groupby(df.outcome).mean()
    f = go.Figure()
    for o in [0, 1]:
        vals = list(zm.loc[o]) + [zm.loc[o].iloc[0]]
        f.add_trace(go.Scatterpolar(r=vals, theta=[LAB[c].split(" (")[0] for c in prof] + [LAB[prof[0]].split(" (")[0]], fill="toself", name=OL[o],
                                    line=dict(color=OC[o]), fillcolor=rgba(OC[o], 0.25), hovertemplate="%{theta}: %{r:+.2f} SD<extra>" + OL[o] + "</extra>"))
    lo_, hi_ = float(zm.values.min()) - 0.05, float(zm.values.max()) + 0.05
    f.update_layout(polar=dict(radialaxis=dict(range=[lo_, hi_], gridcolor=GRID, tickfont=dict(size=9)), angularaxis=dict(gridcolor=GRID)),
                    legend=dict(orientation="h", y=-0.1))
    above = int((zm.loc[1] > 0).sum())
    top2 = [SHORT[c] for c in zm.loc[1].sort_values(ascending=False).index[:2]]
    s.fig(f, f"Radar chart of the average standardised value (z-score) of each measurement; 0 is the cohort average. The event group is above "
             f"average on {above} of {len(prof)} measurements, most of all {top2[0]} ({zm.loc[1].max():+.2f} SD) and {top2[1]}.",
          height=460, chart_type="radar")
    s.table(t1.fillna(""), caption="Table 1: characteristics by outcome. Medians (IQR) or n (%); p-values from Mann–Whitney or chi-square tests, Holm-adjusted.")

    # ------------------------------------------------------------------ model
    s = rep.section("Multivariable logistic regression")
    s.text(f"""The model includes {len(coef) - 1} predictors chosen after a multicollinearity check: diastolic BP and current-smoker status
were dropped because they duplicate systolic BP and cigarettes per day. Continuous predictors are scaled to clinically meaningful units,
so each odds ratio is the change in odds for a realistic difference.""")
    f = go.Figure()
    order = imp.sort_values("OR").index.tolist()
    for mname, off, col, sym in [("Imputed", 0.15, BLUE, "circle"), ("Complete cases", -0.15, ORANGE, "square")]:
        d = ors[ors.model == mname].set_index("predictor").loc[order]
        f.add_trace(go.Scatter(x=d.OR, y=np.arange(len(d)) + off, mode="markers", name=f"{mname}", marker=dict(size=9, color=col, symbol=sym),
                               error_x=dict(type="data", symmetric=False, array=d.ci_high - d.OR, arrayminus=d.OR - d.ci_low, color=col),
                               customdata=np.stack([d.index, d.ci_low, d.ci_high], axis=1),
                               hovertemplate="%{customdata[0]}: OR %{x:.2f} (%{customdata[1]:.2f}–%{customdata[2]:.2f})<extra></extra>"))
    f.add_vline(x=1, line_color=MUTED)
    f.update_layout(xaxis=dict(type="log", title="Adjusted odds ratio (95% CI, log scale)", tickvals=[0.5, 1, 2, 4, 8], ticktext=["0.5", "1", "2", "4", "8"]),
                    yaxis=dict(tickvals=list(range(len(order))), ticktext=order), margin=dict(l=230), legend=dict(orientation="h", y=-0.15))
    s.fig(f, f"Forest plot of adjusted odds ratios: all participants with imputation (n = {n:,}) and complete cases only (n = {cc_n:,}).",
          height=480, chart_type="forest plot")

    s = rep.section("What drives one person's predicted risk", level=3)
    vars_m = [t for t in coef.index if t != "Intercept"]
    mean_x = df[vars_m].mean()
    person = pd.Series({"age": 62, "sex_male": 1, "cigs_per_day": 20, "bp_meds": 0, "prevalent_stroke": 0, "prevalent_hyp": 1, "diabetes": 0,
                        "tot_chol": 260, "sys_bp": 160, "bmi": 28, "heart_rate": 80, "glucose": 90})
    contrib = (person - mean_x) * coef.loc[vars_m, "coef"] / coef.loc[vars_m, "unit"]
    base = coef.loc["Intercept", "coef"] + (mean_x * coef.loc[vars_m, "coef"] / coef.loc[vars_m, "unit"]).sum()
    contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
    names = {"age": "Age 62", "sex_male": "Male", "cigs_per_day": "20 cigarettes/day", "bp_meds": "No BP meds", "prevalent_stroke": "No prior stroke",
             "prevalent_hyp": "Hypertension", "diabetes": "No diabetes", "tot_chol": "Cholesterol 260", "sys_bp": "Systolic BP 160",
             "bmi": "BMI 28", "heart_rate": "Heart rate 80", "glucose": "Glucose 90"}
    final = base + contrib.sum()
    prob = lambda z_: 1 / (1 + np.exp(-z_))
    f = go.Figure(go.Waterfall(orientation="v", measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
                               x=["Average person"] + [names[k] for k in contrib.index] + ["This person"],
                               y=[base] + list(contrib.values) + [0], text=[f"{prob(base) * 100:.1f}%"] + [f"{v:+.2f}" for v in contrib.values] + [f"{prob(final) * 100:.1f}%"],
                               textposition="outside", connector=dict(line=dict(color="#cccccc")),
                               increasing=dict(marker=dict(color=ORANGE)), decreasing=dict(marker=dict(color=BLUE)), totals=dict(marker=dict(color=VIOLET))))
    f.update_traces(cliponaxis=False)
    f.update_layout(yaxis=dict(title="Log-odds of the outcome", range=[min(base, final) - 0.3, max(0, final) + 0.3]),
                    xaxis=dict(tickangle=-40, automargin=True), showlegend=False, margin=dict(b=130, t=50))
    s.fig(f, f"Waterfall chart: how each characteristic moves an example person's predicted risk away from the average person's "
             f"({prob(base) * 100:.1f}%) to {prob(final) * 100:.1f}%. Orange bars raise the log-odds and blue bars lower them. "
             "This is an illustration of the model, not clinical advice.", height=460, chart_type="waterfall")

    # ------------------------------------------------------------------ evaluation
    s = rep.section("How well the model works")
    s.text("All metrics use **5-fold cross-validated** predictions: each person is scored by a model that did not see them during fitting.")
    f = go.Figure()
    for o in [0, 1]:
        f.add_trace(go.Histogram(x=cvp[cvp.outcome == o].pred * 100, name=OL[o], histnorm="percent", marker_color=rgba(OC[o], 0.6),
                                 xbins=dict(start=0, end=80, size=2), marker_line=dict(color="white", width=0.5)))
    f.update_layout(barmode="overlay", xaxis_title="Predicted risk (%)", yaxis_title="% of group", legend=dict(x=0.75, y=0.95))
    s.fig(f, "Distribution of predicted risk for people with and without the outcome. The more the two humps separate, the better the model discriminates.",
          height=380, chart_type="overlaid histogram")
    prec, rec, _ = precision_recall_curve(cvp.outcome, cvp.pred)
    ap = average_precision_score(cvp.outcome, cvp.pred)
    f = make_subplots(rows=1, cols=2, subplot_titles=(f"ROC curve (AUC {perf['AUC_cv']:.2f})", f"Precision–recall (AP {ap:.2f})"))
    f.add_trace(go.Scatter(x=roc.fpr, y=roc.tpr, mode="lines", line=dict(color=BLUE, width=2.5), name="Model", hovertemplate="FPR %{x:.2f}, TPR %{y:.2f}<extra></extra>"), 1, 1)
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dash"), name="Chance", hoverinfo="skip"), 1, 1)
    keep = np.unique(np.linspace(0, len(rec) - 1, 300).astype(int))
    f.add_trace(go.Scatter(x=rec[keep], y=prec[keep], mode="lines", line=dict(color=ORANGE, width=2.5), name="Model (PR)", showlegend=False,
                           hovertemplate="Recall %{x:.2f}, precision %{y:.2f}<extra></extra>"), 1, 2)
    f.add_hline(y=overall / 100, line_dash="dash", line_color=MUTED, row=1, col=2, annotation_text=f"baseline {overall:.1f}%", annotation_position="top right")
    f.update_xaxes(title_text="False positive rate", range=[0, 1], row=1, col=1)
    f.update_yaxes(title_text="True positive rate", range=[0, 1], row=1, col=1)
    f.update_xaxes(title_text="Recall (sensitivity)", range=[0, 1], row=1, col=2)
    f.update_yaxes(title_text="Precision (PPV)", range=[0, 1], row=1, col=2)
    f.update_layout(legend=dict(orientation="h", y=-0.2))
    s.fig(f, f"ROC and precision–recall curves. Because only {overall:.0f}% of people have the outcome, precision stays modest even at moderate recall.",
          height=420, chart_type="ROC + PR curves")
    mx = max(cal.pred.max(), cal.obs.max()) * 1.1
    f = go.Figure([go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=MUTED, dash="dot"), name="Perfect calibration"),
                   go.Scatter(x=cal.pred, y=cal.obs, mode="lines+markers", marker=dict(size=9, color=ORANGE), line=dict(color=ORANGE),
                              name="Observed by decile", customdata=cal.n, hovertemplate="predicted %{x:.1%}, observed %{y:.1%} (n=%{customdata})<extra></extra>")])
    f.update_layout(xaxis=dict(title="Mean predicted risk", tickformat=".0%", range=[0, mx]), yaxis=dict(title="Observed rate", tickformat=".0%", range=[0, mx]),
                    legend=dict(x=0.02, y=0.98))
    s.fig(f, "Calibration: predicted against observed risk by tenth of predicted risk.", height=400, chart_type="calibration plot")
    ts = np.linspace(0.05, 0.5, 46)
    y = cvp.outcome.values == 1
    rows = []
    for t in ts:
        fl_ = cvp.pred.values >= t
        tp_, fp_, fn_, tn_ = (fl_ & y).sum(), (fl_ & ~y).sum(), (~fl_ & y).sum(), (~fl_ & ~y).sum()
        rows.append((t * 100, tp_ / (tp_ + fn_) * 100, tn_ / (tn_ + fp_) * 100, tp_ / (tp_ + fp_) * 100 if tp_ + fp_ else np.nan, fl_.mean() * 100))
    tc = pd.DataFrame(rows, columns=["t", "Sensitivity", "Specificity", "PPV", "Flagged"])
    f = go.Figure()
    for c_, col in [("Sensitivity", BLUE), ("Specificity", GREEN), ("PPV", ORANGE), ("Flagged", MUTED)]:
        f.add_trace(go.Scatter(x=tc.t, y=tc[c_], mode="lines", name=c_, line=dict(color=col, width=2.5 if c_ != "Flagged" else 1.5, dash="dot" if c_ == "Flagged" else "solid"),
                               hovertemplate=f"cut-off %{{x:.0f}}%: {c_} %{{y:.0f}}%<extra></extra>"))
    f.update_layout(xaxis_title="Cut-off for flagging (predicted risk, %)", yaxis=dict(title="%", range=[0, 100]), hovermode="x unified",
                    legend=dict(orientation="h", y=-0.2))
    th = thr.set_index("threshold")
    s.fig(f, "How sensitivity, specificity, PPV and the share flagged change with the cut-off.", height=420, chart_type="metric curves")
    s.findings([f"Cross-validated AUC {perf['AUC_cv']:.3f} vs {perf['AUC_training']:.3f} on the training data, so there is little overfitting.",
                f"At a 15% cut-off, {th.loc[0.15, 'flagged_%']:.0f}% of people are flagged, catching {th.loc[0.15, 'sensitivity_%']:.0f}% of events "
                f"with a PPV of {th.loc[0.15, 'PPV_%']:.0f}%. At 30%, {th.loc[0.30, 'flagged_%']:.0f}% are flagged with a PPV of {th.loc[0.30, 'PPV_%']:.0f}%.",
                f"Average precision is {ap:.2f}, against a baseline of {overall / 100:.2f} for random guessing."])

    s = rep.section("Model checks", level=3)
    s.table(tests.assign(p=tests.p.map(lambda v: f"{v:.3f}")).rename(columns={"test": "Test (vs main model)", "LR_chi2": "LR χ²", "AIC_change": "AIC change"}),
            caption="Likelihood-ratio tests of an extra interaction term and of cubic-spline terms. None is significant at 0.05.")
    pc = df.assign(pred=cvp.pred.values * 100).sample(800, random_state=11)
    f = go.Figure(go.Parcoords(
        line=dict(color=pc.pred, colorscale=SEQ, showscale=True, colorbar=dict(title="Pred. risk %")),
        dimensions=[dict(label="Age", values=pc.age), dict(label="Systolic BP", values=pc.sys_bp), dict(label="Glucose", values=pc.glucose),
                    dict(label="Cholesterol", values=pc.tot_chol), dict(label="BMI", values=pc.bmi), dict(label="Cigs/day", values=pc.cigs_per_day),
                    dict(label="Predicted risk %", values=pc.pred), dict(label="Outcome", values=pc.outcome, tickvals=[0, 1], ticktext=["No", "Yes"])]))
    f.update_layout(margin=dict(l=60, r=80, t=50, b=30))
    s.fig(f, "Parallel coordinates for a random sample of 800 participants, coloured by predicted risk. Drag along an axis to select a range, "
             "for example the highest predicted risks, and see their profiles and outcomes.", height=460, chart_type="parallel coordinates")

    # ------------------------------------------------------------------ limitations
    s = rep.section("Limitations and reproducibility")
    s.text(f"""- **Observational data.** Odds ratios are adjusted associations and may still be confounded.
- **Outcome definition.** The outcome label may not match the original study's definition (see `data/README.md`).
- **Imputation.** Single median imputation does not carry its own uncertainty. The complete-case model (n = {cc_n:,}) agrees.
- **Internal validation only.** Cross-validation checks for overfitting, not whether the model works in other populations.
- **Risk calculator and waterfall.** These illustrate the model; they are not clinical tools.

**Reproduce:** `python src/heart_pipeline.py`, run the notebooks, then `python src/build_dashboard.py` and `python src/build_report.py`.
GitHub Actions re-runs the pipeline and notebooks on every pull request.""")

    OUT.write_text(rep.render(), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB, {sum(1 for s in rep.sections for b in s.blocks if b[0] == 'fig')} figures)")


if __name__ == "__main__":
    main()
