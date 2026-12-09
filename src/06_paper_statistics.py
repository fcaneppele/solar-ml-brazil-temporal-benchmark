"""Recompute every number quoted in the text, tables and captions of the paper.

Reads data/raw/ and results/tables/ (produced by 01_run_pipeline.py) and writes
  results/tables/paper_statistics.txt  human-readable summary
  results/tables/paper_numbers.csv     one row per quoted quantity (key, value at full precision,
                                       description, source), used for the claim-evidence map

v1.1.0: extends the v1.0.0 script with Table I and the site description (Section II-A),
the Spearman statistics (II-C), the design constants (Section III), the variance-compression
and darkest-decile diagnostics, the per-algorithm bias check (IV-D), the grouped-importance
shares (IV-E) and the derived quantities of Sections V and VI.
"""
from pathlib import Path
import importlib.util
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
T = "results/tables"

spec = importlib.util.spec_from_file_location("pipe", "src/01_run_pipeline.py")
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)  # definitions only; main() is not executed

r = pd.read_csv(f"{T}/results_all.csv")
dm = pd.read_csv(f"{T}/diebold_mariano.csv")
imp = pd.read_csv(f"{T}/grouped_permutation_importance_F1.csv")
shift = pd.read_csv(f"{T}/covariate_shift.csv")
dp = pd.read_csv(f"{T}/daily_predictions.csv.gz", parse_dates=["date"])
P = {k: g.set_index("date")["value"] for k, g in dp.groupby(["City", "FeatureSet", "Model", "TestYear"])}

CITY = list(pipe.CITIES)
key = ["City", "FeatureSet", "TestYear"]
sel = r[r.is_selected].copy()
FLEX = ["RF", "GBT", "SVM", "GAM"]
CWSES = [c for c in CITY if pipe.CITIES[c][2] in ("Center-West", "Southeast", "South")]

rows, out = [], []
w = out.append


def R(k, v, desc, src):
    rows.append({"key": k, "value": float(v) if not isinstance(v, str) else v, "description": desc, "source": src})
    return v


# ---------------------------------------------------------------- data and sites (II-A, II-B)
raw = {c: pd.read_csv(f"data/raw/{c.replace(' ', '_')}.csv", index_col=0, parse_dates=True) for c in CITY}
for c, d in raw.items():
    R(f"data.ndays.{c}", len(d), "days in raw series 2020-01-01..2025-12-31", "data/raw")
    R(f"data.nmissing.{c}", int(d.isna().sum().sum() + (d == -999).sum().sum()), "missing values", "data/raw")
lats = [-v[0] for v in pipe.CITIES.values()]
R("sites.lat_min_S", min(lats), "northernmost latitude (deg S)", "01_run_pipeline.CITIES")
R("sites.lat_max_S", max(lats), "southernmost latitude (deg S)", "01_run_pipeline.CITIES")
R("sites.lat_span", max(lats) - min(lats), "latitudinal span (deg)", "01_run_pipeline.CITIES")

w("== Table I: training period 2020-2023 ==")
t1 = []
for c, d in raw.items():
    d = d[d.index.year.isin(pipe.TRAIN_YEARS)]
    H = d[pipe.TARGET]
    mm = H.groupby(d.index.month).mean()
    vals = {"lat": pipe.CITIES[c][0], "lon": pipe.CITIES[c][1], "H": H.mean(), "SD": H.std(), "mlo": mm.min(),
            "mhi": mm.max(), "KT": (H / d.TOA_SW_DWN).mean(), "cloud": d.CLOUD_AMT.mean(),
            "mrange": mm.max() - mm.min(), "dd": H.diff().abs().mean()}
    for k, v in vals.items():
        R(f"t1.{k}.{c}", v, f"Table I / II-A {k}", "data/raw (2020-2023)")
    t1.append(pd.Series(vals, name=c))
t1 = pd.DataFrame(t1)
w(t1.round(3).to_string())
R("data.ntrain", int(raw[CITY[0]].index.year.isin(pipe.TRAIN_YEARS).sum()), "training days", "data/raw")
for ty in pipe.TEST_YEARS:
    R(f"data.ntest.{ty}", int((raw[CITY[0]].index.year == ty).sum()), f"test days {ty}", "data/raw")

# ---------------------------------------------------------------- Spearman (II-C, Fig. 2)
cols = ["T2M", "DTR", "RH2M", "WS2M", "PS", "PRECTOTCORR", "TOA_SW_DWN", "CLOUD_AMT"]
SP = {}
for c, d in raw.items():
    d = d[d.index.year <= 2023].copy()
    d["DTR"] = d.T2M_MAX - d.T2M_MIN
    SP[c] = {k: spearmanr(d[k], d[pipe.TARGET])[0] for k in cols}
SP = pd.DataFrame(SP).T
for c in CITY:
    for k in cols:
        R(f"sp.{k}.{c}", SP.loc[c, k], "Spearman rho, training period", "data/raw (2020-2023)")
R("sp.cloud_all_negative", float((SP.CLOUD_AMT < 0).all()), "cloud rho < 0 at every site (1 = true)", "data/raw")
inland = ["Brasilia", "Cuiaba", "Belo Horizonte", "Sao Paulo"]
near = ["T2M", "DTR", "RH2M", "WS2M", "PS", "PRECTOTCORR"]
R("sp.inland_max_abs", SP.loc[inland, near].abs().max().max(), "max |rho| near-surface vars, inland CW/SE sites",
  "data/raw")
w("\n== Spearman (training) ==\n" + SP.round(3).to_string())

# ---------------------------------------------------------------- design constants (III)
models = pipe.make_models()
for m, (est, grid) in models.items():
    n = int(np.prod([len(v) for v in grid.values()])) if grid else 1
    R(f"design.nconfig.{m}", n, "grid configurations", "01_run_pipeline.make_models")
R("design.rf_trees", models["RF"][0].n_estimators, "RF trees", "01_run_pipeline.make_models")
R("design.gam_knots", models["GAM"][0].named_steps["sp"].n_knots, "GAM knots", "01_run_pipeline.make_models")
R("design.gam_degree", models["GAM"][0].named_steps["sp"].degree, "GAM spline degree", "01_run_pipeline.make_models")
R("design.seed", pipe.SEED, "random seed", "01_run_pipeline.SEED")
R("design.cv_folds", 4, "TimeSeriesSplit(n_splits=4)", "01_run_pipeline.main")
R("design.cv_block", len(raw[CITY[0]].loc[:"2023"]) // 5, "validation block (days)", "TimeSeriesSplit: n // (k+1)")
R("design.clim_window", 15, "climatology moving window (days)", "01_run_pipeline.climatology_ref")
R("design.perm_repeats", 20, "permutation repeats", "01_run_pipeline.grouped_perm_importance")
R("design.nw_lag_unique", float(dm.NW_lag.nunique() == 1 and dm.NW_lag.iloc[0] == 5), "NW lag = 5 in all tests",
  "diebold_mariano.csv")
R("design.holm_family", int(dm[dm.is_selected].groupby("Reference").size().unique()[0]), "tests per reference",
  "diebold_mariano.csv")
R("design.nruns", len(r), "model runs", "results_all.csv")
R("design.ncomb_2024", int((r.TestYear == 2024).sum()), "runs in 2024", "results_all.csv")

# ---------------------------------------------------------------- IV-A
w("\n== Mean of the selected model per predictor set and test year ==")
mean = sel.groupby(["FeatureSet", "TestYear"])[["R2", "nRMSE_%", "MBE", "Skill_vs_Climatology",
                                                "Skill_vs_Persistence"]].mean()
w(mean.round(4).to_string())
for (fs, ty), row in mean.iterrows():
    R(f"mean.R2.{fs}.{ty}", row.R2, "mean R2, selected", "results_all.csv[is_selected]")
    R(f"mean.SS.{fs}.{ty}", 100 * row.Skill_vs_Climatology, "mean skill vs clim (%)", "results_all.csv[is_selected]")
    R(f"mean.nRMSE.{fs}.{ty}", row["nRMSE_%"], "mean nRMSE (%)", "results_all.csv[is_selected]")
    R(f"mean.MBE.{fs}.{ty}", row.MBE, "mean MBE", "results_all.csv[is_selected]")
g = sel.pivot_table(index=["City", "TestYear"], columns="FeatureSet", values="Skill_vs_Climatology")
gr = sel.pivot_table(index=["City", "TestYear"], columns="FeatureSet", values="R2")
gain = 100 * (g.F1 - g.F0)
R("gain.median.F0F1", gain.median(), "median skill gain F0->F1 (pp)", "results_all.csv[is_selected]")
R("gain.median.F1F2", 100 * (g.F2 - g.F1).median(), "median skill gain F1->F2 (pp)", "results_all.csv[is_selected]")
R("gain.max.F0F1", gain.max(), "max skill gain F0->F1 (pp)", "results_all.csv[is_selected]")
R("order.all", float(((g.F0 < g.F1) & (g.F1 < g.F2) & (gr.F0 < gr.F1) & (gr.F1 < gr.F2)).all()),
  "F0<F1<F2 for R2 and skill everywhere (1 = true)", "results_all.csv[is_selected]")
for (c, ty), v in gain.items():
    R(f"gain.F0F1.{c}.{ty}", v, "skill gain F0->F1 (pp)", "results_all.csv[is_selected]")
for ty in pipe.TEST_YEARS:
    gg = gain.xs(ty, level="TestYear").loc[CWSES]
    R(f"gain.CWSES.min.{ty}", gg.min(), "min gain CW/SE/S (pp)", "results_all.csv[is_selected]")
    R(f"gain.CWSES.max.{ty}", gg.max(), "max gain CW/SE/S (pp)", "results_all.csv[is_selected]")
w(f"\nMedian skill gain F0->F1: {gain.median():.2f} pp; F1->F2: {100 * (g.F2 - g.F1).median():.2f} pp")
w("Skill gain F0->F1 (pp):\n" + gain.round(2).unstack().to_string())

x = r.assign(sk=100 * r.Skill_vs_Climatology)
tot = ((x.sk - x.sk.mean()) ** 2).sum()
eta = {}
for f in ["FeatureSet", "Model", "City", "TestYear"]:
    m = x.groupby(f).sk.transform("mean")
    eta[f] = ((m - x.sk.mean()) ** 2).sum() / tot
    R(f"eta2.{f}", 100 * eta[f], "eta2 (%)", "results_all.csv (360 runs)")
R("eta2.residual", 100 * (1 - sum(eta.values())), "interactions (%)", "results_all.csv (360 runs)")
w("\n== Variance decomposition (%) ==\n" + str({k: round(100 * v, 3) for k, v in eta.items()}))

ss = sel.set_index(key)
for c in CITY:
    for fs in ["F0", "F1", "F2"]:
        for ty in pipe.TEST_YEARS:
            s = ss.loc[(c, fs, ty)]
            R(f"sel.SS.{c}.{fs}.{ty}", 100 * s.Skill_vs_Climatology, "skill vs clim (%)", "results_all.csv[is_selected]")
            R(f"sel.R2.{c}.{fs}.{ty}", s.R2, "R2", "results_all.csv[is_selected]")
            R(f"sel.nRMSE.{c}.{fs}.{ty}", s["nRMSE_%"], "nRMSE (%)", "results_all.csv[is_selected]")
            R(f"sel.MBE.{c}.{fs}.{ty}", s.MBE, "MBE", "results_all.csv[is_selected]")
            R(f"sel.SSp.{c}.{fs}.{ty}", 100 * s.Skill_vs_Persistence, "skill vs pers (%)", "results_all.csv[is_selected]")
            R(f"sel.model.{c}.{fs}.{ty}", s.Model, "selected model", "results_all.csv[is_selected]")
f0i = ss.xs("F0", level="FeatureSet").loc[["Brasilia", "Cuiaba", "Belo Horizonte"]].Skill_vs_Climatology * 100
R("f0.interior.min", f0i.min(), "F0 skill min, Brasilia/Cuiaba/BH", "results_all.csv[is_selected]")
R("f0.interior.max", f0i.max(), "F0 skill max, Brasilia/Cuiaba/BH", "results_all.csv[is_selected]")

# ---------------------------------------------------------------- IV-B and Table V
w("\n== Algorithms (Table V) ==")
r["rank"] = r.groupby(key).RMSE.rank()
last = r.loc[r.groupby(key).RMSE.idxmax()]
tab = pd.DataFrame({"mean_rank": r.groupby("Model")["rank"].mean(),
                    "test_optimal": r[r.is_oracle].Model.value_counts(),
                    "selected": r[r.is_selected].Model.value_counts(),
                    "last": last.Model.value_counts()}).fillna(0)
for fs in ["F0", "F1", "F2"]:
    tab[f"medSS_{fs}"] = 100 * r[r.FeatureSet == fs].groupby("Model").Skill_vs_Climatology.median()
tab["beats_clim_raw"] = dm[dm.Reference == "clim"].groupby("Model").beats_5pct_raw.sum()
w(tab.round(3).to_string())
for m, row in tab.iterrows():
    for col, v in row.items():
        R(f"t5.{col}.{m}", v, f"Table V {col}", "results_all.csv / diebold_mariano.csv")
lf = last.groupby(["FeatureSet", "Model"]).size()
for fs in ["F0", "F1", "F2"]:
    for m in ["Linear", "CART"]:
        R(f"last.{fs}.{m}", lf.get((fs, m), 0), "cases ranked last", "results_all.csv")
flex = r[r.Model.isin(FLEX)].groupby(key).Skill_vs_Climatology.agg(lambda v: v.max() - v.min())
all6 = r.groupby(key).Skill_vs_Climatology.agg(lambda v: v.max() - v.min())
for fs in ["F0", "F1", "F2"]:
    R(f"range.flex.{fs}", 100 * flex.xs(fs, level="FeatureSet").median(), "median skill range, 4 flexible (pp)",
      "results_all.csv")
    R(f"range.all6.{fs}", 100 * all6.xs(fs, level="FeatureSet").median(), "median skill range, 6 models (pp)",
      "results_all.csv")
srt = r.sort_values("RMSE").groupby(key).RMSE.apply(lambda v: 100 * (v.iloc[1] - v.iloc[0]) / v.iloc[0])
R("oracle.runnerup.median", srt.median(), "median RMSE gap optimal vs runner-up (% of RMSE)", "results_all.csv")
rho = [spearmanr(gg.CV_RMSE_train, gg.RMSE)[0] for _, gg in r.groupby(key)]
R("cv.spearman.median", np.median(rho), "median Spearman CV vs test RMSE", "results_all.csv")
R("sel.eq.oracle", (sel.Model.values == sel.Oracle.values).sum(), "selected == test-optimal (cases)", "results_all.csv")
o = r[r.is_oracle].set_index(key).Skill_vs_Climatology
loss = 100 * (o - sel.set_index(key).Skill_vs_Climatology)
R("loss.median", loss.median(), "cost of honest selection, median (pp)", "results_all.csv")
R("loss.mean", loss.mean(), "cost of honest selection, mean (pp)", "results_all.csv")
R("loss.max", loss.max(), "cost of honest selection, max (pp)", "results_all.csv")
lk = loss.idxmax()
R("loss.max.case", f"{lk[0]} {lk[1]} {lk[2]}", "case of max loss", "results_all.csv")
R("loss.max.selmodel", ss.loc[lk].Model, "selected model in that case", "results_all.csv")
R("loss.max.selrank", r.set_index(key + ["Model"]).loc[(*lk, ss.loc[lk].Model)]["rank"], "test rank of that model",
  "results_all.csv")
ratio = (r.RMSE / r.CV_RMSE_train).groupby(r.FeatureSet).median()
ratio_sel = (sel.RMSE / sel.CV_RMSE_train).groupby(sel.FeatureSet).median()
for fs in ["F0", "F1", "F2"]:
    R(f"ratio.all.{fs}", ratio[fs], "median test/CV RMSE, all 360", "results_all.csv")
    R(f"ratio.sel.{fs}", ratio_sel[fs], "median test/CV RMSE, selected 60", "results_all.csv")
R("recife.sdmin", float(t1.SD.idxmin() == "Recife"), "Recife lowest daily SD in Table I (1 = true)", "data/raw")
R("recife.cloudmin", float(t1.cloud.idxmin() == "Recife"), "Recife lowest cloud in Table I (1 = true)", "data/raw")

# ---------------------------------------------------------------- IV-C
w("\n== Diebold-Mariano, selected model, Holm 5% ==")
d = dm[dm.is_selected]
cnt = d.groupby(["Reference", "FeatureSet"]).beats_5pct_holm.sum()
w(cnt.to_string())
for (ref, fs), v in cnt.items():
    R(f"dm.holm.{ref}.{fs}", v, "significant after Holm (of 20)", "diebold_mariano.csv")
sets = {ref: set(map(tuple, d[(d.Reference == ref) & ~d.beats_5pct_holm][["City", "FeatureSet", "TestYear"]].values))
        for ref in ["clim", "pers"]}
R("dm.sets_differ", float(sets["clim"] != sets["pers"]), "non-significant cases differ clim vs pers (1 = true)",
  "diebold_mariano.csv")
nf0 = sorted((c, ty) for c, fs, ty in sets["clim"] if fs == "F0")
R("dm.f0.nonsig", "; ".join(f"{c} {ty}" for c, ty in nf0), "non-significant F0 cases vs clim", "diebold_mariano.csv")
R("dm.f0.nonsig.nsites", len({c for c, _ in nf0}), "sites with >=1 non-significant F0 year", "diebold_mariano.csv")
nf1 = sorted((c, ty) for c, fs, ty in sets["clim"] if fs == "F1")
R("dm.f1.nonsig", "; ".join(f"{c} {ty}" for c, ty in nf1), "non-significant F1 cases vs clim", "diebold_mariano.csv")
dd_ = d[(d.Reference == "clim")].set_index(key)
R("dm.cuiaba.F1.2024.pholm", dd_.loc[("Cuiaba", "F1", 2024)].p_holm_selected, "Holm p", "diebold_mariano.csv")
f1p = sel[sel.FeatureSet == "F1"].set_index(["City", "TestYear"]).Skill_vs_Persistence * 100
R("pers.F1.min", f1p.min(), "F1 skill vs persistence, min (%)", "results_all.csv[is_selected]")
R("pers.F1.min.case", " ".join(map(str, f1p.idxmin())), "case", "results_all.csv[is_selected]")
R("pers.F1.max", f1p.max(), "F1 skill vs persistence, max (%)", "results_all.csv[is_selected]")
R("pers.F1.max.case", " ".join(map(str, f1p.idxmax())), "case", "results_all.csv[is_selected]")
f0r2 = sel[sel.FeatureSet == "F0"].pivot(index="City", columns="TestYear", values="R2")
for ty in pipe.TEST_YEARS:
    R(f"f0.R2.argmax.{ty}", f0r2[ty].idxmax(), "site with highest F0 R2", "results_all.csv[is_selected]")
climr = sel[sel.FeatureSet == "F0"].pivot(index="City", columns="TestYear", values="RMSE_Climatology")
R("clim.rmse.Recife.2024", climr.loc["Recife", 2024], "climatology RMSE Recife 2024", "results_all.csv")
R("clim.rmse.argmin.2024", climr[2024].idxmin(), "site with lowest climatology RMSE 2024", "results_all.csv")

# ---------------------------------------------------------------- IV-D (selected F1)
w("\n== Error structure of the selected F1 model ==")
f1 = sel[sel.FeatureSet == "F1"].merge(shift, on=["City", "Region", "TestYear"])
diag = []
for _, row in f1.iterrows():
    obs = P[(row.City, "F1", "_obs", row.TestYear)]
    est = P[(row.City, "F1", row.Model, row.TestYear)]
    dark = obs < obs.quantile(0.10)
    diag.append({"City": row.City, "TestYear": row.TestYear, "Model": row.Model,
                 "sd_ratio": 100 * est.std() / obs.std(), "dark_err": (est[dark] - obs[dark]).mean()})
diag = pd.DataFrame(diag)
w(diag.round(4).to_string())
R("compress.min", diag.sd_ratio.min(), "SD ratio min (%)", "daily_predictions.csv.gz")
R("compress.max", diag.sd_ratio.max(), "SD ratio max (%)", "daily_predictions.csv.gz")
R("dark.min", diag.dark_err.min(), "darkest-decile error min", "daily_predictions.csv.gz")
R("dark.max", diag.dark_err.max(), "darkest-decile error max", "daily_predictions.csv.gz")
for _, row in diag.iterrows():
    R(f"dark.{row.City}.{row.TestYear}", row.dark_err, "darkest-decile error", "daily_predictions.csv.gz")
    R(f"compress.{row.City}.{row.TestYear}", row.sd_ratio, "SD ratio (%)", "daily_predictions.csv.gz")
for ty in pipe.TEST_YEARS:
    o_ = diag[diag.TestYear == ty].sort_values("dark_err", ascending=False).City.tolist()
    R(f"dark.order.{ty}", ", ".join(o_), "sites by darkest-decile error, descending", "daily_predictions.csv.gz")
R("mbe.pos.count", (f1.MBE > 0).sum(), "F1 MBE > 0 (of 20)", "results_all.csv[is_selected]")
mx = f1.loc[f1.MBE.idxmax()]
R("mbe.max", mx.MBE, "F1 MBE max", "results_all.csv[is_selected]")
R("mbe.max.case", f"{mx.City} {mx.TestYear}", "case", "results_all.csv[is_selected]")
neg = f1[f1.MBE <= 0]
R("mbe.neg.cases", "; ".join(f"{a} {b}" for a, b in zip(neg.City, neg.TestYear)), "F1 MBE <= 0", "results_all.csv")
bshare = 100 * f1.MBE ** 2 / f1.RMSE ** 2
f1 = f1.assign(bshare=bshare)
w("\nSquared bias share of MSE (%), F1:\n" + f1[["City", "TestYear", "bshare"]].round(2).to_string())
top = f1[f1.City.isin(CWSES) & (f1.bshare >= 17.5)]
R("bshare.max", f1.bshare.max(), "max MBE^2/MSE (%)", "results_all.csv[is_selected]")
R("bshare.top.min", top.bshare.min(), "min of site-years >= 17.5% (CW/SE/S)", "results_all.csv[is_selected]")
R("bshare.top.cases", "; ".join(f"{a} {b}" for a, b in zip(top.City, top.TestYear)), "site-years >= 17.5%",
  "results_all.csv[is_selected]")
mc = sel[sel.FeatureSet == "F1"].set_index(["City", "TestYear"]).MBE_Climatology
mc_ex = mc.drop(("Porto Alegre", 2024))
R("climmbe.min.ex", mc_ex.min(), "clim MBE min, 19 site-years", "results_all.csv")
R("climmbe.max.ex", mc_ex.max(), "clim MBE max, 19 site-years", "results_all.csv")
R("climmbe.PoA.2024", mc.loc[("Porto Alegre", 2024)], "clim MBE PoA 2024", "results_all.csv")
for v in ["d_RH2M", "d_DTR", "d_T2M", "d_ALLSKY_SFC_SW_DWN", "d_CLOUD_AMT", "d_PRECTOTCORR"]:
    R(f"pearson.{v}", np.corrcoef(f1[v], f1.MBE)[0, 1], "Pearson r(MBE, shift), n = 20", "results_all + covariate_shift")
five = ["Manaus", "Brasilia", "Cuiaba", "Belo Horizonte", "Sao Paulo"]
s24 = shift[(shift.TestYear == 2024)].set_index("City")
R("shift24.T2M.min", s24.loc[five].d_T2M.min(), "2024 dT2M min, 5 sites", "covariate_shift.csv")
R("shift24.T2M.max", s24.loc[five].d_T2M.max(), "2024 dT2M max, 5 sites", "covariate_shift.csv")
R("shift24.RH.min", s24.loc[five].d_RH2M.min(), "2024 dRH min, 5 sites", "covariate_shift.csv")
R("shift24.RH.max", s24.loc[five].d_RH2M.max(), "2024 dRH max, 5 sites", "covariate_shift.csv")
R("shift24.H.absmax", s24.loc[five].d_ALLSKY_SFC_SW_DWN.abs().max(), "2024 |dH| max, 5 sites", "covariate_shift.csv")
R("shift24.PoA.RH", s24.loc["Porto Alegre"].d_RH2M, "2024 dRH PoA", "covariate_shift.csv")
R("shift24.PoA.cloud", s24.loc["Porto Alegre"].d_CLOUD_AMT, "2024 dCLOUD PoA", "covariate_shift.csv")
R("shift24.RH.wetter", "; ".join(s24.index[s24.d_RH2M > 0]), "sites with dRH > 0 in 2024", "covariate_shift.csv")
fl = r[(r.FeatureSet == "F1") & (r.TestYear == 2024) & r.City.isin(five) & r.Model.isin(FLEX)]
R("flex24.pos", (fl.MBE > 0).sum(), "flexible learners MBE > 0, 5 sites 2024 (of 20)", "results_all.csv")
R("flex24.n", len(fl), "cases", "results_all.csv")
R("flex24.min", fl.MBE.min(), "min MBE", "results_all.csv")
R("flex24.max", fl.MBE.max(), "max MBE", "results_all.csv")
four = ["Manaus", "Brasilia", "Belo Horizonte", "Sao Paulo"]
s25 = shift[(shift.TestYear == 2025)].set_index("City")
R("shift25.RH.max", s25.loc[four].d_RH2M.max(), "2025 dRH max (least negative), 4 sites", "covariate_shift.csv")
R("shift25.RH.min", s25.loc[four].d_RH2M.min(), "2025 dRH min, 4 sites", "covariate_shift.csv")
R("shift25.DTR.min", s25.loc[four].d_DTR.min(), "2025 dDTR min, 4 sites", "covariate_shift.csv")
R("shift25.DTR.max", s25.loc[four].d_DTR.max(), "2025 dDTR max, 4 sites", "covariate_shift.csv")
R("mbe25.four.allpos", float((f1[(f1.TestYear == 2025) & f1.City.isin(four)].MBE > 0).all()),
  "positive F1 MBE in 2025 at the 4 sites (1 = true)", "results_all.csv[is_selected]")

# ---------------------------------------------------------------- IV-E (RF, F1, mean of test years)
gi = imp[imp.Which == "RF"].groupby(["City", "Group"]).dRMSE_mean.mean().unstack().reindex(CITY).clip(lower=0)
share = 100 * gi.div(gi.sum(axis=1), axis=0)
w("\n== Grouped importance share, RF F1 (%) ==\n" + share.round(3).to_string())
GN = {"Precipitation": "precip", "Relative humidity": "rh", "Diurnal temperature range": "dtr",
      "Temperature (T2M)": "t2m", "Astronomical (TOA, DOY)": "astro", "Wind and pressure": "wp"}
for c in CITY:
    for gname, k in GN.items():
        R(f"imp.{k}.{c}", share.loc[c, gname], "importance share (%)", "grouped_permutation_importance_F1.csv (RF)")
cw = share.loc[CWSES]
R("imp.astro.CWSES.min", cw["Astronomical (TOA, DOY)"].min(), "astro share min CW/SE/S", "importance (RF)")
R("imp.astro.CWSES.max", cw["Astronomical (TOA, DOY)"].max(), "astro share max CW/SE/S", "importance (RF)")
R("imp.astro.CWSES.largest", float((cw.idxmax(axis=1) == "Astronomical (TOA, DOY)").all()),
  "astro largest at every CW/SE/S site (1 = true)", "importance (RF)")
cw2 = cw.drop(["Curitiba", "Porto Alegre"])
R("imp.precip.CWSES2.min", cw2.Precipitation.min(), "precip min, CW/SE/S excl. Curitiba/PoA", "importance (RF)")
R("imp.precip.CWSES2.max", cw2.Precipitation.max(), "precip max, CW/SE/S excl. Curitiba/PoA", "importance (RF)")
R("imp.dtr.CWSES2.min", cw2["Diurnal temperature range"].min(), "DTR min, same sites", "importance (RF)")
R("imp.dtr.CWSES2.max", cw2["Diurnal temperature range"].max(), "DTR max, same sites", "importance (RF)")
second = cw2.apply(lambda s: set(s.sort_values(ascending=False).index[1:3]), axis=1)
R("imp.second_third_are_precip_dtr",
  float(all(v == {"Precipitation", "Diurnal temperature range"} for v in second)),
  "2nd and 3rd groups are precip and DTR at those sites (1 = true)", "importance (RF)")
R("imp.dtr.max", share["Diurnal temperature range"].max(), "max DTR share", "importance (RF)")
R("imp.dtr.top2", ", ".join(share["Diurnal temperature range"].sort_values(ascending=False).index[:2]),
  "sites with the two largest DTR shares", "importance (RF)")
R("imp.minor.max", share[["Temperature (T2M)", "Wind and pressure"]].max().max(), "max share T2M or wind+pressure",
  "importance (RF)")

# ---------------------------------------------------------------- V, VI (derived)
R("bias.red.2024", 100 * (1 - mean.loc[("F2", 2024)].MBE / mean.loc[("F1", 2024)].MBE), "mean-bias reduction F1->F2 (%)",
  "results_all.csv[is_selected]")
R("bias.red.2025", 100 * (1 - mean.loc[("F2", 2025)].MBE / mean.loc[("F1", 2025)].MBE), "mean-bias reduction F1->F2 (%)",
  "results_all.csv[is_selected]")
f1s = sel[sel.FeatureSet == "F1"]
R("nrmse.F1.min", f1s["nRMSE_%"].min(), "F1 nRMSE min (%)", "results_all.csv[is_selected]")
R("nrmse.F1.max", f1s["nRMSE_%"].max(), "F1 nRMSE max (%)", "results_all.csv[is_selected]")
Htest = {(c, ty): raw[c].loc[str(ty), pipe.TARGET].mean() for c in CITY for ty in pipe.TEST_YEARS}
aff = f1s[f1s.MBE >= 0.295].copy()  # "a positive bias of 0.3 to 0.56" (values that round to >= 0.30)
aff["pct"] = [100 * m / Htest[(c, ty)] for m, c, ty in zip(aff.MBE, aff.City, aff.TestYear)]
R("biaspct.min", aff.pct.min(), "MBE / mean test H (%), F1 MBE >= 0.3", "results_all + data/raw")
R("biaspct.max", aff.pct.max(), "MBE / mean test H (%), F1 MBE >= 0.3", "results_all + data/raw")
R("biaspct.mbe.min", aff.MBE.min(), "smallest MBE in that set", "results_all.csv[is_selected]")
w("\nBias as share of mean test-year H (F1, MBE >= 0.3):\n" +
  aff[["City", "TestYear", "MBE", "pct"]].round(3).to_string())

# ---- v1.1.1: numbers added in the revised manuscript (R3 consolidation)
import inspect
from sklearn.model_selection import TimeSeriesSplit
xx = r.assign(sk=100 * r.Skill_vs_Climatology)
x01 = xx[xx.FeatureSet.isin(["F0", "F1"])]
tot01 = ((x01.sk - x01.sk.mean()) ** 2).sum()
e01 = {f: ((x01.groupby(f).sk.transform("mean") - x01.sk.mean()) ** 2).sum() / tot01
       for f in ["FeatureSet", "Model", "City", "TestYear"]}
for f, v_ in e01.items():
    R(f"eta2.F0F1.{f}", 100 * v_, "eta2 (%), F0 and F1 only", "results_all.csv (240 runs)")
R("eta2.F0F1.interactions", 100 * (1 - sum(e01.values())), "interactions (%), F0 and F1 only", "results_all.csv (240 runs)")
R("eta2.F0F1.nruns", len(x01), "runs with F0 or F1", "results_all.csv")
for ty in pipe.TEST_YEARS:
    f0y = sel[(sel.FeatureSet == "F0") & (sel.TestYear == ty)].set_index("City")
    R(f"f0.SS.Recife.rank.{ty}", int(f0y.Skill_vs_Climatology.rank(ascending=False)["Recife"]),
      "rank of Recife F0 skill among 10 sites (1 = highest)", "results_all.csv[is_selected]")
    d_ = dm[(dm.City == "Recife") & (dm.FeatureSet == "F0") & (dm.TestYear == ty) & dm.is_selected
            & (dm.Reference == "clim")].iloc[0]
    R(f"dm.Recife.F0.{ty}.p_raw", d_.p_value, "DM p-value vs climatology, unadjusted", "diebold_mariano.csv")
    R(f"dm.Recife.F0.{ty}.p_holm", d_.p_holm_selected, "DM p-value vs climatology, Holm", "diebold_mariano.csv")
mb = sel.pivot_table(index=["City", "TestYear"], columns="FeatureSet", values="MBE").xs(2025, level=1)
R("mbe.F1gtF0.2025", int((mb.F1 > mb.F0).sum()), "sites with F1 MBE above F0 MBE, 2025", "results_all.csv[is_selected]")
R("design.hln_h", inspect.signature(pipe.dm_test).parameters["h"].default, "HLN horizon h", "01_run_pipeline.dm_test")
first_tr = len(next(iter(TimeSeriesSplit(n_splits=4).split(np.arange(int(raw[CITY[0]].index.year.isin(pipe.TRAIN_YEARS).sum())))))[0])
R("design.cv_first_train", first_tr, "days used to fit the first CV fold", "01_run_pipeline (TimeSeriesSplit(4))")
R("bshare.top.n", len(top), "number of site-years with squared-bias share >= 17.5%", "results_all.csv[is_selected]")

pd.DataFrame(rows).to_csv(f"{T}/paper_numbers.csv", index=False, float_format="%.10g")
open(f"{T}/paper_statistics.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
print(f"\n{len(rows)} quantities written to {T}/paper_numbers.csv")
