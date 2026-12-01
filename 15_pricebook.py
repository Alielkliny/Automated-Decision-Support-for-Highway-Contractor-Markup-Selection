"""Rival item price book: firm-level item-mix price features for every (letting, firm) pool row, from earlier lettings only.

For specification item p and firm k, the price level is the shrunk mean of log(unit price / estimate unit price) over
the firm's earlier bids, pulled toward the market mean of p (empirical Bayes, kappa letting observations).
item_mix_lr = sum_p w_lp * m_kp, with w_lp the share of letting l's estimate in item p.
Usage: python 15_pricebook.py --processed DIR [--kappa 5]
Adds columns to i1_pool.parquet (written as i1_pool_pb.parquet) and to i1_lettings.parquet (i1_lettings_pb.parquet).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--kappa", type=float, default=5.0)
    a = ap.parse_args()
    t0 = time.time()
    pr = Path(a.processed)
    D = pd.read_parquet(pr / "txdot_items.parquet")
    L = pd.read_parquet(pr / "i1_lettings.parquet")
    P = pd.read_parquet(pr / "i1_pool.parquet")
    D = D[(D["ee_up"] > 0) & (D["price"] > 0) & (D["qty"] > 0)].copy()
    D["ext_ee"] = D["qty"] * D["ee_up"]
    D["lri"] = np.clip(np.log(D["price"] / D["ee_up"]), -3, 3)
    D = D.merge(L[["letting_id", "date"]], on="letting_id")
    specs = np.array(sorted(D["spec_item"].unique()))
    sidx = {s: i for i, s in enumerate(specs)}
    S = len(specs)
    # letting weights over spec items (from the estimate, known before bidding)
    items_u = D.drop_duplicates(["letting_id", "item_code", "qty", "ee_up"])
    W = items_u.groupby(["letting_id", "spec_item"])["ext_ee"].sum().unstack(fill_value=0.0)
    W = W.div(W.sum(1), axis=0)
    W = W.reindex(columns=specs, fill_value=0.0)
    let_ids = list(W.index)
    lpos = {l: i for i, l in enumerate(let_ids)}
    Wm = W.to_numpy()
    ldate = L.set_index("letting_id")["date"].reindex(let_ids).values.astype("datetime64[D]").astype(np.int64)
    # firm-letting-spec observations: extension-weighted mean log ratio per (firm, letting, spec)
    D["wlri"] = D["lri"] * D["ext_ee"]
    F = D.groupby(["firm", "letting_id", "spec_item"]).agg(s=("wlri", "sum"), w=("ext_ee", "sum")).reset_index()
    F["m"] = F["s"] / F["w"]
    F["d"] = F["letting_id"].map(dict(zip(let_ids, ldate)))
    F["p"] = F["spec_item"].map(sidx)
    # global (market) cumulative means by date
    G = F.groupby(["d", "p"])["m"].agg(["sum", "count"]).reset_index()
    gd = np.array(sorted(G["d"].unique()))
    gsum = np.zeros((len(gd), S))
    gcnt = np.zeros((len(gd), S))
    gi = np.searchsorted(gd, G["d"].to_numpy())
    np.add.at(gsum, (gi, G["p"].to_numpy()), G["sum"].to_numpy())
    np.add.at(gcnt, (gi, G["p"].to_numpy()), G["count"].to_numpy())
    gsum, gcnt = np.cumsum(gsum, 0), np.cumsum(gcnt, 0)

    def market_prior(dates):
        k = np.searchsorted(gd, dates, side="left") - 1  # strictly earlier dates
        out = np.zeros((len(dates), S))
        ok = k >= 0
        out[ok] = gsum[k[ok]] / np.maximum(gcnt[k[ok]], 1)
        cnt = np.zeros((len(dates), S))
        cnt[ok] = gcnt[k[ok]]
        return out, cnt

    # letting-level market index of the item mix
    gm_l, _ = market_prior(ldate)
    L_add = pd.DataFrame({"letting_id": let_ids, "mix_market_lr": (Wm * gm_l).sum(1)})
    # per firm cumulative states
    P = P.merge(L[["letting_id", "date"]], on="letting_id", how="left")
    P["d"] = P["date"].values.astype("datetime64[D]").astype(np.int64)
    P["li"] = P["letting_id"].map(lpos)
    out_mix = np.full(len(P), np.nan)
    out_cov = np.zeros(len(P))
    out_dev = np.full(len(P), np.nan)
    Fg = dict(tuple(F.groupby("firm")))
    for k, idx in P.groupby("firm").indices.items():
        rows = P.iloc[idx]
        ok = rows["li"].notna().to_numpy()
        if not ok.any():
            continue
        r_idx = idx[ok]
        rows = rows[ok]
        li = rows["li"].astype(int).to_numpy()
        dts = rows["d"].to_numpy()
        gm, _ = market_prior(dts)
        Fk = Fg.get(k)
        if Fk is None:
            m = gm
            cov = np.zeros(len(rows))
        else:
            fd = np.array(sorted(Fk["d"].unique()))
            fs = np.zeros((len(fd), S))
            fc = np.zeros((len(fd), S))
            fi = np.searchsorted(fd, Fk["d"].to_numpy())
            np.add.at(fs, (fi, Fk["p"].to_numpy()), Fk["m"].to_numpy())
            np.add.at(fc, (fi, Fk["p"].to_numpy()), 1.0)
            fs, fc = np.cumsum(fs, 0), np.cumsum(fc, 0)
            kk = np.searchsorted(fd, dts, side="left") - 1
            ns = np.zeros((len(rows), S))
            ss = np.zeros((len(rows), S))
            has = kk >= 0
            ns[has] = fc[kk[has]]
            ss[has] = fs[kk[has]]
            m = (ss + a.kappa * gm) / (ns + a.kappa)
            cov = (Wm[li] * (ns > 0)).sum(1)
        mix = (Wm[li] * m).sum(1)
        out_mix[r_idx] = mix
        out_cov[r_idx] = cov
        out_dev[r_idx] = mix - (Wm[li] * gm).sum(1)
    P["item_mix_lr"] = out_mix
    P["item_cov"] = out_cov
    P["item_dev"] = out_dev
    P = P.drop(columns=["d", "li", "date"])
    L2 = L.merge(L_add, on="letting_id", how="left")
    P.to_parquet(pr / "i1_pool_pb.parquet")
    L2.to_parquet(pr / "i1_lettings_pb.parquet")
    # check on training years: does the firm's item-mix deviation predict its bid ratio within the letting?
    bids = P[(P["bid"] == 1) & P["lr"].notna()].merge(L[["letting_id", "date"]], on="letting_id")
    tr = bids[(bids["date"] <= "2020-12-31") & bids["item_dev"].notna() & bids["lr"].between(np.log(0.3), np.log(3))].copy()
    tr["lr_w"] = tr["lr"] - tr.groupby("letting_id")["lr"].transform("mean")
    tr["dev_w"] = tr["item_dev"] - tr.groupby("letting_id")["item_dev"].transform("mean")
    tr = tr[tr.groupby("letting_id")["lr"].transform("size") >= 2]
    slope = float((tr["lr_w"] * tr["dev_w"]).sum() / (tr["dev_w"] ** 2).sum())
    corr = float(np.corrcoef(tr["lr_w"], tr["dev_w"])[0, 1])
    rng = np.random.default_rng(20261114)
    lets = tr["letting_id"].unique()
    grp = dict(tuple(tr.groupby("letting_id")[["lr_w", "dev_w"]]))
    bs = []
    xy = np.array([(g["lr_w"] * g["dev_w"]).sum() for g in grp.values()])
    xx = np.array([(g["dev_w"] ** 2).sum() for g in grp.values()])
    for _ in range(2000):
        cnt = np.bincount(rng.integers(0, len(lets), len(lets)), minlength=len(lets))
        bs.append((cnt @ xy) / (cnt @ xx))
    res = {"pool_rows": int(len(P)), "rows_with_mix": int(np.isfinite(out_mix).sum()), "median_item_cov_bidders": float(P.loc[P["bid"] == 1, "item_cov"].median()),
           "premise_within_letting_slope": slope, "premise_slope_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "premise_slope_ci95_lo": float(np.percentile(bs, 2.5)), "premise_within_letting_corr": corr, "n_bids": int(len(tr)), "seconds": round(time.time() - t0, 1)}
    (pr / "pricebook_profile.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
