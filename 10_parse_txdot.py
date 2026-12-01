"""Parse TxDOT state construction bid tabulations (series 'sc') into letting and bid tables.

Usage: python 10_parse_txdot.py --zips DIR --out-dir DIR
Outputs: txdot_lettings.parquet, txdot_bids.parquet, txdot_provenance.csv, txdot_profile.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

MONEY = r"\$([\d,]+\.\d\d)"


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def field(t: str, pat: str):
    m = re.search(pat, t)
    return m.group(1).strip() if m else None


def parse_one(t: str, fname: str, archive: str) -> tuple[dict, list[dict]]:
    head = t[:6000]
    L = {
        "file": fname, "archive": archive,
        "county": field(head, r"COUNTY\s+(.+?)\s{2,}"),
        "control": field(head, r"CONTROL\s+([\d\-]+)"),
        "project": field(head, r"PROJECT\s+(.+?)\s{2,}"),
        "type": field(head, r"TYPE\s+(.+?)\s{2,}"),
        "date": field(head, r"DATE\s+(\d\d/\d\d/\d\d)"),
        "time_raw": field(head, r"TIME\s+(.+?)\s{2,}"),
        "contract": field(head, r"CONTRACT NUMBER\s+(\d+)"),
        "length": field(head, r"LENGTH\s+([\d\.]+)"),
        "hwy": field(head, r"AUSTIN\s+(\S+(?:\s\S+)?)\s"),
    }
    m = re.search(r"AUSTIN\s+(\S+(?:\s\S+)?)\s+(\d{4})\s+(\d{3})\s+(\d+)", head)
    if m:
        L["hwy"], L["job"], L["cty"], L["div"] = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    L["time_unit"] = "calendar" if L.get("time_raw") and "CALENDAR" in L["time_raw"].upper() else (
        "working" if L.get("time_raw") and "WORKING" in L["time_raw"].upper() else "other")
    L["n_items"] = len(re.findall(r"^\s{2,}\d{6,10}\s+\S", t, flags=re.M))
    ee = re.search(MONEY + r"\s+\*+ESTIMATE", head)
    L["ee"] = float(ee.group(1).replace(",", "")) if ee else np.nan
    bids = []
    for m in re.finditer(r"BIDDER\s+(\d+)\s+" + MONEY + r"\s+(.+)", head):
        bids.append({"rank": int(m.group(1)), "bid": float(m.group(2).replace(",", "")), "name": m.group(3).strip()})
    L["n_bidders"] = len(bids)
    return L, bids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    lets, bids, prov = [], [], []
    for zp in sorted(glob.glob(os.path.join(a.zips, "sc*.zip"))):
        prov.append({"file": zp, "bytes": os.path.getsize(zp), "sha256": sha256(zp), "tag": "REAL",
                     "license_note": "TxDOT public bid tabulations (Texas Public Information Act); no explicit open license found"})
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if not n.upper().endswith(".TXT"):
                continue
            t = z.read(n).decode("latin-1")
            L, B = parse_one(t, n, os.path.basename(zp))
            lid = f"{os.path.basename(zp)[2:8]}_{n}"
            L["letting_id"] = lid
            lets.append(L)
            for b in B:
                b["letting_id"] = lid
                bids.append(b)
    Ld = pd.DataFrame(lets)
    Ld["date"] = pd.to_datetime(Ld["date"], format="%m/%d/%y", errors="coerce")
    Ld["days"] = pd.to_numeric(Ld["time_raw"].str.extract(r"(\d+)")[0], errors="coerce")
    Bd = pd.DataFrame(bids)
    Bd = Bd.merge(Ld[["letting_id", "ee", "date", "n_bidders"]], on="letting_id", how="left")
    Bd["ratio"] = Bd["bid"] / Bd["ee"]
    Bd["name_key"] = Bd["name"].str.upper().str.replace(r"[^A-Z0-9 ]", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    Ld.to_parquet(out / "txdot_lettings.parquet")
    Bd.to_parquet(out / "txdot_bids.parquet")
    pd.DataFrame(prov).to_csv(out / "txdot_provenance.csv", index=False)
    ok = Ld[(Ld["n_bidders"] >= 2) & (Ld["ee"] > 0)]
    prof = {
        "archives": len(prov), "lettings": int(len(Ld)), "lettings_with_ee": int(Ld["ee"].notna().sum()),
        "lettings_2plus_bidders": int(len(ok)), "bids": int(len(Bd)), "bidders_unique": int(Bd["name_key"].nunique()),
        "date_range": [str(Ld["date"].min().date()), str(Ld["date"].max().date())],
        "bidders_per_letting": Ld["n_bidders"].describe().round(2).to_dict(),
        "ee_median": float(Ld["ee"].median()), "ee_p10_p90": [float(Ld["ee"].quantile(0.1)), float(Ld["ee"].quantile(0.9))],
        "low_bid_ratio_median": float(Bd[Bd["rank"] == 1]["ratio"].median()),
        "ratio_p01_p99": [float(Bd["ratio"].quantile(0.01)), float(Bd["ratio"].quantile(0.99))],
        "rank_order_check_share": float(Bd.sort_values(["letting_id", "rank"]).groupby("letting_id")["bid"].apply(lambda s: s.is_monotonic_increasing).mean()),
        "bidders_with_10plus_bids": int((Bd["name_key"].value_counts() >= 10).sum()),
        "types_top": Ld["type"].value_counts().head(8).to_dict(),
        "years": Ld["date"].dt.year.value_counts().sort_index().to_dict(),
    }
    (out / "txdot_profile.json").write_text(json.dumps(prof, indent=1, default=str))
    print(json.dumps(prof, indent=1, default=str))


if __name__ == "__main__":
    main()
