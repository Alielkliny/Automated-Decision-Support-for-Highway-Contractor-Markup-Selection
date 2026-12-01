"""Build the letting-by-firm candidate pool with pre-letting features (Idea 1), compiled with Numba.

Same features, same row order and same definitions as 11_features.py; the double loop over lettings and firms runs
in a compiled kernel instead of Python. Every feature of a (letting, firm) row uses only lettings dated strictly
before the letting date.
Usage: python 11_features_fast.py --processed DIR [--out-suffix SUFFIX]
Outputs: i1_lettings{suffix}.parquet, i1_pool{suffix}.parquet.
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("feat_slow", str(Path(__file__).with_name("11_features.py")))
_slow = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_slow)
type_group = _slow.type_group


@nb.njit(cache=True)
def count_rows(T, off, D):
    nl, nf = T.shape[0], off.shape[0] - 1
    cnt = np.zeros(nl, np.int64)
    for i in range(nl):
        t = T[i]
        c = 0
        for k in range(nf):
            d = D[off[k]:off[k + 1]]
            hi = np.searchsorted(d, t)
            lo = np.searchsorted(d, t - 730)
            if hi - lo > 0:
                c += 1
        cnt[i] = c
    return cnt


@nb.njit(cache=True)
def fill_rows(T, LC, LG, LEE, LLOGEE, off, D, C, G, EE, LR, WON, LOGEE, FIRST, start, IL, IF, OI, OF):
    nl, nf = T.shape[0], off.shape[0] - 1
    for i in range(nl):
        t = T[i]
        p = start[i]
        for k in range(nf):
            a, b = off[k], off[k + 1]
            d = D[a:b]
            hi = np.searchsorted(d, t)
            lo730 = np.searchsorted(d, t - 730)
            n730 = hi - lo730
            if n730 <= 0:
                continue
            lo365 = np.searchsorted(d, t - 365)
            lo180 = np.searchsorted(d, t - 180)
            lo90 = np.searchsorted(d, t - 90)
            s0, s1 = a + lo730, a + hi
            ncty = 0
            ntg = 0
            wins = 0
            sew = 0.0
            for j in range(s0, s1):
                if C[j] == LC[i]:
                    ncty += 1
                if G[j] == LG[i]:
                    ntg += 1
                wins += WON[j]
                sew += EE[j] * WON[j]
            back = 0.0
            for j in range(a + lo180, s1):
                back += EE[j] * WON[j]
            mean180 = sew / 4.0
            med = np.median(LOGEE[s0:s1])
            lrw = LR[s0:s1]
            IL[p] = i
            IF[p] = k
            OI[p, 0] = n730
            OI[p, 1] = hi - lo365
            OI[p, 2] = hi - lo90
            OI[p, 3] = ncty
            OI[p, 4] = ntg
            OI[p, 5] = wins
            OF[p, 0] = wins / n730
            OF[p, 1] = back / LEE[i]
            OF[p, 2] = back / mean180 if mean180 > 0 else 0.0
            OF[p, 3] = float(t - d[hi - 1])
            OF[p, 4] = med
            OF[p, 5] = abs(LLOGEE[i] - med)
            OF[p, 6] = np.mean(lrw)
            OF[p, 7] = np.std(lrw) if n730 > 1 else np.nan
            OF[p, 8] = float(t - FIRST[k]) / 365.25
            p += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out-suffix", default="")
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
    tg_codes = {g: i for i, g in enumerate(sorted(set(L["tgroup"]) | set(B["tgroup"])))}
    firms, parts = [], []
    for k, g in B.groupby("name_key"):
        firms.append(k)
        parts.append(g)
    off = np.zeros(len(parts) + 1, np.int64)
    off[1:] = np.cumsum([len(g) for g in parts])
    cat = pd.concat(parts)
    D = cat["date"].values.astype("datetime64[D]").astype(np.int64)
    C = cat["cty"].to_numpy(np.int64)
    G = cat["tgroup"].map(tg_codes).to_numpy(np.int64)
    EE = cat["ee"].to_numpy(np.float64)
    LR = cat["lr"].to_numpy(np.float64)
    WON = cat["won"].to_numpy(np.int64)
    LOGEE = cat["log_ee"].to_numpy(np.float64)
    FIRST = np.array([D[off[k]:off[k + 1]].min() for k in range(len(firms))], np.int64)
    L = L.sort_values("date").reset_index(drop=True)
    L["dnum"] = L["date"].values.astype("datetime64[D]").astype(np.int64)
    T = L["dnum"].to_numpy(np.int64)
    cnt = count_rows(T, off, D)
    start = np.zeros(len(T), np.int64)
    start[1:] = np.cumsum(cnt)[:-1]
    n = int(cnt.sum())
    IL = np.zeros(n, np.int64)
    IF = np.zeros(n, np.int64)
    OI = np.zeros((n, 6), np.int64)
    OF = np.zeros((n, 9), np.float64)
    fill_rows(T, L["cty"].to_numpy(np.int64), L["tgroup"].map(tg_codes).to_numpy(np.int64), L["ee"].to_numpy(np.float64),
              L["log_ee"].to_numpy(np.float64), off, D, C, G, EE, LR, WON, LOGEE, FIRST, start, IL, IF, OI, OF)
    print("kernel done", n, "rows", round(time.time() - t0, 1), flush=True)
    firm_arr = np.array(firms, dtype=object)
    P = pd.DataFrame({"letting_id": L["letting_id"].to_numpy()[IL], "firm": firm_arr[IF]})
    bidkey = set(zip(B["letting_id"], B["name_key"]))
    P["bid"] = [int((l, f) in bidkey) for l, f in zip(P["letting_id"], P["firm"])]
    for j, c in enumerate(["n730", "n365", "n90", "n_cty730", "n_tg730", "wins730"]):
        P[c] = OI[:, j]
    for j, c in enumerate(["winrate730", "backlog_ee", "backlog_rel", "days_since_last", "firm_med_logee", "size_gap",
                           "firm_mean_lr", "firm_sd_lr", "firm_age_y"]):
        P[c] = OF[:, j]
    P["cty_share"] = P["n_cty730"] / P["n730"]
    P["tg_share"] = P["n_tg730"] / P["n730"]
    pool = P.groupby("letting_id").agg(pool_n=("firm", "size"), pool_cty=("n_cty730", lambda v: int((v > 0).sum())))
    L = L.merge(pool, left_on="letting_id", right_index=True, how="left")
    inpool = P[P["bid"] == 1].groupby("letting_id").size()
    L["n_bidders_inpool"] = L["letting_id"].map(inpool).fillna(0).astype(int)
    L["n_outsiders"] = L["n_bidders"] - L["n_bidders_inpool"]
    info = {(r.letting_id, r.name_key): (r.lr, r.rank) for r in B.itertuples()}
    P["lr"] = [info.get((l, f), (np.nan, np.nan))[0] for l, f in zip(P["letting_id"], P["firm"])]
    P["rank"] = [info.get((l, f), (np.nan, np.nan))[1] for l, f in zip(P["letting_id"], P["firm"])]
    L.to_parquet(pr / f"i1_lettings{a.out_suffix}.parquet")
    P.to_parquet(pr / f"i1_pool{a.out_suffix}.parquet")
    print("lettings", len(L), "pool rows", len(P), "positives", int(P["bid"].sum()), "bids total", len(B),
          "outsider share", round(float(L["n_outsiders"].sum() / L["n_bidders"].sum()), 3), "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
