"""Write results/tables/selected_summary.csv: one row per site x predictor set x test year
with the ex-ante selected model (60 rows), used for Table IV of the paper.

Columns: all columns of results_all.csv for the selected model, plus
  sig_c / ph_c  significantly better than climatology after Holm (DM < 0 and Holm p < 0.05) / Holm p
  sig_p / ph_p  the same against persistence
  ci            site index, north to south (0 = Manaus ... 9 = Porto Alegre)

New in v1.1.0 (the file was distributed before without its generating script).
"""
from pathlib import Path
import os
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
T = "results/tables"
CITY = ["Manaus", "Fortaleza", "Recife", "Brasilia", "Cuiaba", "Belo Horizonte",
        "Rio de Janeiro", "Sao Paulo", "Curitiba", "Porto Alegre"]

res = pd.read_csv(f"{T}/results_all.csv")
dm = pd.read_csv(f"{T}/diebold_mariano.csv")
sel = res[res.is_selected].copy()
k = ["City", "FeatureSet", "TestYear", "Model"]
for ref, suf in [("clim", "c"), ("pers", "p")]:
    d = dm[dm.is_selected & (dm.Reference == ref)][k + ["beats_5pct_holm", "p_holm_selected"]]
    d = d.rename(columns={"beats_5pct_holm": f"sig_{suf}", "p_holm_selected": f"ph_{suf}"})
    sel = sel.merge(d, on=k, how="left")
sel["ci"] = sel.City.map({c: i for i, c in enumerate(CITY)})
assert len(sel) == 60 and sel[["sig_c", "sig_p", "ci"]].notna().all().all()
sel.to_csv(f"{T}/selected_summary.csv", index=False)
print(f"selected_summary.csv: {len(sel)} rows")
