"""Download the NASA/POWER daily point data used in the study (optional).

Ten Brazilian state capitals, 2020-01-01 to 2025-12-31, Renewable Energy (RE) community,
local solar time (LST), the ten variables used by the pipeline:
  ALLSKY_SFC_SW_DWN (target), TOA_SW_DWN, T2M, T2M_MAX, T2M_MIN, RH2M, WS2M, PS, PRECTOTCORR, CLOUD_AMT

The files in data/raw/ are the exact inputs used in the paper (retrieved on 2026-10-07).
NASA/POWER may reprocess its products, so a new download can differ slightly from that
snapshot. By default this script never overwrites data/raw/.

Usage (from any folder):
  python src/00_download_power_data.py                 # download only the files missing in data/raw/
  python src/00_download_power_data.py --force         # re-download and overwrite data/raw/
  python src/00_download_power_data.py --outdir DIR    # write to DIR instead of data/raw/
  python src/00_download_power_data.py --check DIR     # download to DIR and compare with data/raw/

Each run appends the retrieval date and the POWER API version to <outdir>/retrieval_log.csv.
v1.1.0: replaces src/00_download_power.py of v1.0.0 (same request; adds --outdir, --check and the log).
v1.1.1: --check also requires identical dates and columns and exits with status 1 if anything differs.
"""
from pathlib import Path
import argparse
import datetime as dt
import os
import time
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

START, END = "20200101", "20251231"
PARAMS = ["ALLSKY_SFC_SW_DWN", "TOA_SW_DWN", "T2M", "T2M_MAX", "T2M_MIN",
          "RH2M", "WS2M", "PS", "PRECTOTCORR", "CLOUD_AMT"]
CITIES = {  # same coordinates as src/01_run_pipeline.py
    "Manaus": (-3.119, -60.022), "Fortaleza": (-3.732, -38.527), "Recife": (-8.054, -34.881),
    "Brasilia": (-15.794, -47.882), "Cuiaba": (-15.601, -56.097), "Belo Horizonte": (-19.917, -43.935),
    "Rio de Janeiro": (-22.907, -43.173), "Sao Paulo": (-23.550, -46.633),
    "Curitiba": (-25.428, -49.273), "Porto Alegre": (-30.035, -51.218),
}
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def fetch_power(lat, lon, retries=4):
    q = {"parameters": ",".join(PARAMS), "community": "RE", "longitude": lon, "latitude": lat,
         "start": START, "end": END, "format": "JSON", "time-standard": "LST"}
    for k in range(retries):
        try:
            r = requests.get(URL, params=q, timeout=120)
            r.raise_for_status()
            js = r.json()
            df = pd.DataFrame(js["properties"]["parameter"])
            df.index = pd.to_datetime(df.index, format="%Y%m%d")
            df.index.name = "date"
            version = js.get("header", {}).get("api", {}).get("version", "")
            return df[PARAMS].replace(-999.0, np.nan), version
        except Exception as e:  # network or API error: retry with back-off
            print(f"  attempt {k + 1} failed: {e}")
            time.sleep(5 * (k + 1))
    raise RuntimeError("NASA/POWER download failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    ap.add_argument("--outdir", default="data/raw")
    ap.add_argument("--check", metavar="DIR", help="download to DIR and compare with data/raw")
    a = ap.parse_args()
    outdir = a.check or a.outdir
    force = a.force or bool(a.check)
    os.makedirs(outdir, exist_ok=True)
    log = []
    for city, (lat, lon) in CITIES.items():
        path = f"{outdir}/{city.replace(' ', '_')}.csv"
        if os.path.exists(path) and not force:
            print(f"{city}: kept existing {path}")
            continue
        print(f"{city}: downloading...")
        df, version = fetch_power(lat, lon)
        df.to_csv(path)
        log.append({"retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "city": city, "lat": lat, "lon": lon, "api_version": version, "rows": len(df),
                    "missing": int(df.isna().sum().sum())})
    if log:
        lp = f"{outdir}/retrieval_log.csv"
        pd.DataFrame(log).to_csv(lp, mode="a", index=False, header=not os.path.exists(lp))
    if a.check:
        print("\nMax |new - data/raw| per variable (identical files give 0):")
        rows = []
        for city in CITIES:
            fn = f"{city.replace(' ', '_')}.csv"
            old = pd.read_csv(f"data/raw/{fn}", index_col=0, parse_dates=True)
            new = pd.read_csv(f"{outdir}/{fn}", index_col=0, parse_dates=True)
            same_dates = new.index.equals(old.index)
            same_cols = list(new.columns) == list(old.columns)
            if same_dates and same_cols:
                diff = (new[PARAMS] - old[PARAMS]).abs().max()
            else:  # v1.1.1: different dates or columns are reported, never aligned silently
                diff = pd.Series(float("nan"), index=PARAMS)
            diff["same_dates"], diff["same_columns"] = same_dates, same_cols
            diff["n_missing_new"] = int(new[PARAMS].isna().sum().sum())
            rows.append(diff.rename(city))
        rep = pd.DataFrame(rows)
        print(rep.to_string())
        rep.to_csv(f"{outdir}/check_vs_data_raw.csv")
        ok = bool(rep.same_dates.all() and rep.same_columns.all() and (rep[PARAMS].fillna(1) == 0).all().all())
        print("\nIDENTICAL to data/raw" if ok else "\nDIFFERENT from data/raw (see check_vs_data_raw.csv)")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
