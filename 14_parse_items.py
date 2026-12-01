"""Parse item-level unit prices of TxDOT state construction bid tabulations.

Usage: python 14_parse_items.py --zips DIR --processed DIR
Output: txdot_items.parquet with letting_id, item_code, spec_item, unit, qty, ee_up, rank, price, firm (name key)
and items_profile.json (reconciliation of item totals with bid totals).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ITEM = re.compile(r"^\s{2,4}(\d{3,12})\s+(.+?)\s+([A-Z][A-Z0-9]{0,4})\s+([\d,]+\.\d{3})\s+([\d,]+\.\d+)((?:\s+-?[\d,]+\.\d*)*)\s*$")
CONT = re.compile(r"^\s+BIDDERS\s+(\d+)\s*-\s*(\d+)((?:\s+-?[\d,]+\.\d*)*)\s*$")
NUM = re.compile(r"-?[\d,]+\.\d*")


def nums(s):
    return [float(x.replace(",", "")) for x in NUM.findall(s or "")]


def parse_items(t: str):
    out = []
    cur = None
    for line in t.splitlines():
        m = ITEM.match(line)
        if m:
            if cur:
                out.append(cur)
            code = m.group(1)
            cur = {"item_code": code, "desc": m.group(2).strip(), "unit": m.group(3), "qty": float(m.group(4).replace(",", "")),
                   "ee_up": float(m.group(5).replace(",", "")), "prices": {}}
            for k, v in enumerate(nums(m.group(6)), start=1):
                cur["prices"][k] = v
            continue
        c = CONT.match(line)
        if c and cur:
            lo = int(c.group(1))
            for k, v in enumerate(nums(c.group(3)), start=lo):
                cur["prices"][k] = v
    if cur:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True)
    ap.add_argument("--processed", required=True)
    a = ap.parse_args()
    pr = Path(a.processed)
    rows = []
    for zp in sorted(glob.glob(os.path.join(a.zips, "sc*.zip"))):
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if not n.upper().endswith(".TXT"):
                continue
            lid = f"{os.path.basename(zp)[2:8]}_{n}"
            t = z.read(n).decode("latin-1")
            for it in parse_items(t):
                for k, p in it["prices"].items():
                    rows.append((lid, it["item_code"], it["desc"], it["unit"], it["qty"], it["ee_up"], k, p))
    D = pd.DataFrame(rows, columns=["letting_id", "item_code", "desc", "unit", "qty", "ee_up", "rank", "price"])
    D["spec_item"] = D["item_code"].str[:3]
    B = pd.read_parquet(pr / "txdot_bids.parquet")[["letting_id", "rank", "name_key", "bid", "ee"]]
    D = D.merge(B, on=["letting_id", "rank"], how="left")
    D = D.rename(columns={"name_key": "firm"})
    # reconciliation: item extension sums against the bid total and the estimate
    ext = D.assign(x=D["qty"] * D["price"]).groupby(["letting_id", "rank"]).agg(ext=("x", "sum"), bid=("bid", "first"))
    ext["rel_err"] = (ext["ext"] - ext["bid"]).abs() / ext["bid"]
    eext = D.drop_duplicates(["letting_id", "item_code", "qty", "ee_up"]).assign(x=lambda d: d["qty"] * d["ee_up"]).groupby("letting_id").agg(eext=("x", "sum"), ee=("ee", "first"))
    eext["rel_err"] = (eext["eext"] - eext["ee"]).abs() / eext["ee"]
    D.to_parquet(pr / "txdot_items.parquet")
    prof = {"item_price_rows": int(len(D)), "lettings_with_items": int(D["letting_id"].nunique()),
            "distinct_item_codes": int(D["item_code"].nunique()), "distinct_spec_items": int(D["spec_item"].nunique()),
            "rows_without_firm": int(D["firm"].isna().sum()),
            "bid_total_reconciled_within_0.5pct": float((ext["rel_err"] < 0.005).mean()),
            "bid_total_reconciled_within_2pct": float((ext["rel_err"] < 0.02).mean()),
            "ee_reconciled_within_0.5pct": float((eext["rel_err"] < 0.005).mean()),
            "median_items_per_letting": float(D.groupby("letting_id")["item_code"].nunique().median())}
    (pr / "items_profile.json").write_text(json.dumps(prof, indent=1))
    print(json.dumps(prof, indent=1))


if __name__ == "__main__":
    main()
