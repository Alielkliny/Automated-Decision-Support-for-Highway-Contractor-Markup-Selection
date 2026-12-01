"""Build the letting-by-firm candidate pool with pre-letting features (Idea 1).

Every feature of a (letting, firm) row uses only lettings dated strictly before the letting date.
Usage: python 11_features.py --processed DIR [--end YYYY-MM-DD]
Outputs: i1_lettings.parquet (letting features), i1_pool.parquet (candidate rows with labels).
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

TYPE_GROUPS = [
    ("bridge", r"BRIDGE|OVERPASS|CULVERT|INTERCHANGE|STRS|STRUCT"),
    ("seal_overlay", r"SEAL|OVERLAY|RESURFAC|MILL|INLAY|HOT MIX|ACP|PREVENTIVE"),
    ("safety", r"SAFETY|HAZARD|GUARD|RUMBLE|FIXED OBJ|BARRIER|CABLE"),
    ("signal_illum", r"SIGNAL|ILLUM|LIGHT|ITS\b|TRAFFIC MANAGEMENT"),
    ("widen_new", r"WIDEN|ADD LANE|NEW LOCATION|CONSTRUCT|RECONSTRUCT|INTERCHANGE|FRONTAGE|LANES"),
    ("rehab_repair", r"REHAB|REPAIR|RESTOR|PAVEMENT|BASE|ROADWAY"),
    ("markings", r"STRIP|MARK|PAVEMENT MARK|SIGN"),
    ("landscape_misc", r"LANDSCAP|SIDEWALK|DRAINAGE|EROSION|MOW|VEGETAT|PEDESTRIAN|BIKE"),
]


def type_group(s: str) -> str:
    s = str(s or "").upper()
    for g, pat in TYPE_GROUPS:
        if re.search(pat, s):
            return g
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    a = ap.parse_args()
    pr = Path(a.processed)
    t0 = time.time()
    L = pd.read_parquet(pr / "txdot_lettings.parquet")
    B = pd.read_parquet(pr / "txdot_bids.parquet")
    L = L[L["date"].notna() & (L["ee"] > 0)].copy()
    L["tgroup"] = L["type"].map(type_group)
    L["hwy_class"] = L["hwy"].astype(str).str.extract(r"^([A-Z]+)")[0].fillna("NA")
    L["log_ee"] = np.log(L["ee"])
    L["month"] = L["date"].dt.month
    L["t_years"] = (L["date"] - pd.Timestamp("2015-01-01")).dt.days / 365.25
    L["log_days"] = np.log1p(pd.to_numeric(L["days"], errors="coerce"))
    L["log_items"] = np.log1p(L["n_items"])
    L["same_day_lettings"] = L.groupby("date")["letting_id"].transform("count")
    L["cty"] = L["cty"].fillna(-1).astype(int)
    B = B.merge(L[["letting_id", "cty", "tgroup", "log_ee"]], on="letting_id", how="inner")
    B["lr"] = np.log(B["ratio"])
    B["won"] = (B["rank"] == 1).astype(int)
    B = B.sort_values("date")

    # per-firm history arrays
    hist = {}
    for k, g in B.groupby("name_key"):
        hist[k] = {"d": g["date"].values.astype("datetime64[D]").astype(np.int64), "cty": g["cty"].to_numpy(),
                   "tg": g["tgroup"].to_numpy(), "ee": g["ee"].to_numpy(), "lr": g["lr"].to_numpy(),
                   "won": g["won"].to_numpy(), "logee": g["log_ee"].to_numpy()}
    L = L.sort_values("date").reset_index(drop=True)
    L["dnum"] = L["date"].values.astype("datetime64[D]").astype(np.int64)
    bidset = B.groupby("letting_id")["name_key"].apply(set).to_dict()
    bidinfo = {(r.letting_id, r.name_key): (r.lr, r.rank) for r in B.itertuples()}
    first_bid = {k: h["d"].min() for k, h in hist.items()}
    rows = []
    firms = list(hist)
    fd = {k: hist[k]["d"] for k in firms}
    for li, r in enumerate(L.itertuples()):
        t = r.dnum
        bidders = bidset.get(r.letting_id, set())
        for k in firms:
            d = fd[k]
            hi = np.searchsorted(d, t, side="left")  # strictly before the letting date
            lo730 = np.searchsorted(d, t - 730, side="left")
            n730 = hi - lo730
            if n730 <= 0:
                continue
            h = hist[k]
            lo365 = np.searchsorted(d, t - 365, side="left")
            lo180 = np.searchsorted(d, t - 180, side="left")
            lo90 = np.searchsorted(d, t - 90, side="left")
            sl = slice(lo730, hi)
            won730 = h["won"][sl]
            ee730 = h["ee"][sl]
            backlog180 = float((h["ee"][lo180:hi] * h["won"][lo180:hi]).sum())
            mean180 = float((ee730 * won730).sum()) / 4.0
            lr730 = h["lr"][sl]
            rows.append((
                r.letting_id, k, int(k in bidders),
                n730, hi - lo365, hi - lo90,
                int((h["cty"][sl] == r.cty).sum()), int((h["tg"][sl] == r.tgroup).sum()),
                int(won730.sum()), float(won730.mean()),
                backlog180 / r.ee, (backlog180 / mean180) if mean180 > 0 else 0.0,
                float(t - d[hi - 1]), float(np.median(h["logee"][sl])), abs(r.log_ee - float(np.median(h["logee"][sl]))),
                float(lr730.mean()), float(lr730.std()) if n730 > 1 else np.nan,
                float(t - first_bid[k]) / 365.25,
            ))
        if li % 500 == 0:
            print(li, len(rows), round(time.time() - t0, 1), flush=True)
    cols = ["letting_id", "firm", "bid", "n730", "n365", "n90", "n_cty730", "n_tg730", "wins730", "winrate730",
            "backlog_ee", "backlog_rel", "days_since_last", "firm_med_logee", "size_gap", "firm_mean_lr", "firm_sd_lr", "firm_age_y"]
    P = pd.DataFrame(rows, columns=cols)
    P["cty_share"] = P["n_cty730"] / P["n730"]
    P["tg_share"] = P["n_tg730"] / P["n730"]
    pool = P.groupby("letting_id").agg(pool_n=("firm", "size"), pool_cty=("n_cty730", lambda v: int((v > 0).sum())))
    L = L.merge(pool, left_on="letting_id", right_index=True, how="left")
    # outsiders: bidders with no bid in the prior 730 days
    inpool = P[P["bid"] == 1].groupby("letting_id").size()
    L["n_bidders_inpool"] = L["letting_id"].map(inpool).fillna(0).astype(int)
    L["n_outsiders"] = L["n_bidders"] - L["n_bidders_inpool"]
    lr_rank = {kk: v for kk, v in bidinfo.items()}
    P["lr"] = [lr_rank.get((l, f), (np.nan, np.nan))[0] for l, f in zip(P["letting_id"], P["firm"])]
    P["rank"] = [lr_rank.get((l, f), (np.nan, np.nan))[1] for l, f in zip(P["letting_id"], P["firm"])]
    L.to_parquet(pr / "i1_lettings.parquet")
    P.to_parquet(pr / "i1_pool.parquet")
    print("lettings", len(L), "pool rows", len(P), "positives", int(P["bid"].sum()), "bids total", len(B),
          "outsider share", round(float(L["n_outsiders"].sum() / L["n_bidders"].sum()), 3), "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
