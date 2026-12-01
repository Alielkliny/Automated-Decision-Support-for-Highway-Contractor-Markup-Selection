"""Idea 1 models and counterfactual markup backtest.

Fits on lettings dated <= --train-end, scores bidders of lettings in (--eval-start, --eval-end).
Methods:
  Bid-at-EE (naive), Actual-bid (practice), Friedman-1956, Gates-1967, GBM-win-probability,
  LowBid-QuantileGBM, the proposed framework and its ablations.
Usage: python 12_models.py --processed DIR --out-dir DIR --train-end 2020-12-31 --eval-start 2021-01-01 --eval-end 2021-12-31 --tag probe
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

M0 = 0.05
GRID = np.exp(np.linspace(np.log(0.45), np.log(2.6), 500))
RNG = np.random.default_rng(20261114)

LET_FEATS = ["log_ee", "tgroup_c", "hwy_c", "cty", "log_days", "log_items", "month", "same_day_lettings", "pool_n", "pool_cty", "t_years"]
FIRM_FEATS = ["n730", "n365", "n90", "n_cty730", "n_tg730", "wins730", "winrate730", "backlog_ee", "backlog_rel",
              "days_since_last", "firm_med_logee", "size_gap", "firm_mean_lr", "firm_sd_lr", "firm_age_y", "cty_share", "tg_share"]
BACKLOG = ["backlog_ee", "backlog_rel"]
CAT = ["tgroup_c", "hwy_c", "cty"]
PROPOSED = "RivalGame-Markup"


def hgb_cls(feats, seed=0):
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=80,
                                          l2_regularization=1.0, categorical_features=[f in CAT for f in feats],
                                          random_state=seed, early_stopping=True, validation_fraction=0.1)


def hgb_reg(feats, loss="squared_error", quantile=None, seed=0):
    kw = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=32, min_samples_leaf=40, l2_regularization=1.0,
              categorical_features=[f in CAT for f in feats], random_state=seed, early_stopping=True, validation_fraction=0.1)
    if loss == "quantile":
        return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **kw)
    return HistGradientBoostingRegressor(loss=loss, **kw)


def ecdf(sorted_vals):
    def F(x):
        return np.searchsorted(sorted_vals, x, side="right") / len(sorted_vals)
    return F


_PART_CACHE: dict = {}
_BID_CACHE: dict = {}


class Framework:
    """Participation learner + rival bid learner with firm-level preference recovery + backlog state +
    expected-competition coupling, read by a best-response markup layer."""

    def __init__(self, use_part=True, use_recovery=True, use_backlog=True, use_coupling=True, use_affil=True):
        self.use_part, self.use_recovery, self.use_backlog, self.use_coupling = use_part, use_recovery, use_backlog, use_coupling
        self.use_affil = use_affil

    def _ffeats(self):
        return [f for f in FIRM_FEATS if self.use_backlog or f not in BACKLOG]

    def fit(self, Ptr, Ltr, Btr):
        self.pfeats = LET_FEATS + self._ffeats()
        key = tuple(self.pfeats)
        if key not in _PART_CACHE:
            X = Ptr[self.pfeats]
            y = Ptr["bid"].to_numpy()
            part = hgb_cls(self.pfeats).fit(X, y)
            # out-of-fold participation for the expected-competition feature
            oof = np.zeros(len(Ptr))
            for tr, te in GroupKFold(n_splits=3).split(X, y, Ptr["letting_id"]):
                m = hgb_cls(self.pfeats, seed=1).fit(X.iloc[tr], y[tr])
                oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            _PART_CACHE[key] = (part, oof)
        self.part, oof = _PART_CACHE[key]
        Ptr = Ptr.assign(q=oof)
        self.out_rate = Ltr.groupby("tgroup_c")["n_outsiders"].mean().to_dict()
        self.out_rate_all = float(Ltr["n_outsiders"].mean())
        nhat = Ptr.groupby("letting_id")["q"].sum()
        Btr = Btr.assign(nhat=Btr["letting_id"].map(nhat).fillna(0) + Btr["tgroup_c"].map(self.out_rate).fillna(self.out_rate_all))
        Btr = Btr[Btr["lr_ok"]]
        self.bfeats = LET_FEATS + self._ffeats() + (["nhat"] if self.use_coupling else [])
        Xb = Btr[self.bfeats]
        yb = Btr["lr"].to_numpy()
        bkey = (tuple(self.bfeats), tuple(self.pfeats))
        if bkey not in _BID_CACHE:
            bid = hgb_reg(self.bfeats).fit(Xb, yb)
            res = np.zeros(len(Btr))
            for tr, te in GroupKFold(n_splits=3).split(Xb, yb, Btr["letting_id"]):
                m = hgb_reg(self.bfeats, seed=1).fit(Xb.iloc[tr], yb[tr])
                res[te] = yb[te] - m.predict(Xb.iloc[te])
            _BID_CACHE[bkey] = (bid, res)
        self.bid, res = _BID_CACHE[bkey]
        self.sigma = float(np.std(res))
        g = pd.DataFrame({"firm": Btr["firm"].to_numpy(), "e": res})
        if self.use_recovery:
            # empirical-Bayes recovery of each firm's markup offset and dispersion (latent preference weights)
            st = g.groupby("firm")["e"].agg(["mean", "var", "count"])
            kappa_m, kappa_v = 8.0, 8.0
            st["alpha"] = st["count"] / (st["count"] + kappa_m) * st["mean"]
            st["s2"] = (st["count"] * st["var"].fillna(self.sigma ** 2) + kappa_v * self.sigma ** 2) / (st["count"] + kappa_v)
            self.alpha = st["alpha"].to_dict()
            self.sig_k = np.sqrt(st["s2"]).to_dict()
            z = (g["e"] - g["firm"].map(self.alpha)) / g["firm"].map(self.sig_k)
        else:
            self.alpha, self.sig_k = {}, {}
            z = g["e"] / self.sigma
        self.zsorted = np.sort(z.to_numpy())
        self.Fz = ecdf(self.zsorted)
        # affiliation: within-letting correlation of standardized residuals (one-way ANOVA intraclass correlation)
        zz = pd.DataFrame({"l": Btr["letting_id"].to_numpy(), "z": z.to_numpy()})
        gg = zz.groupby("l")["z"]
        kk = gg.size()
        kk = kk[kk >= 2]
        zz = zz[zz["l"].isin(kk.index)]
        gm = zz.groupby("l")["z"].transform("mean")
        msb = ((zz.groupby("l")["z"].mean() - zz["z"].mean()) ** 2 * kk).sum() / (len(kk) - 1)
        msw = ((zz["z"] - gm) ** 2).sum() / (len(zz) - len(kk))
        n0 = (len(zz) - (kk ** 2).sum() / len(zz)) / (len(kk) - 1)
        self.rho_est = float((msb - msw) / (msb + (n0 - 1) * msw))
        self.rho = self.rho_est if self.use_affil else 0.0
        self.navg = Ltr.groupby("tgroup_c")["n_bidders"].mean().to_dict()
        self.navg_all = float(Ltr["n_bidders"].mean())
        return self

    def letting_terms(self, Pl, Lrow):
        """Rival components of one letting: participation q, bid mean mu and scale sg per pool firm, outsiders."""
        tg = Lrow["tgroup_c"]
        lam = self.out_rate.get(tg, self.out_rate_all)
        if self.use_part:
            q = self.part.predict_proba(Pl[self.pfeats])[:, 1]
        else:
            nav = self.navg.get(tg, self.navg_all)
            q = np.full(len(Pl), max(nav - 1 - lam, 0.1) / max(len(Pl), 1))
        nhat = q.sum() + lam
        Xb = Pl.assign(nhat=nhat)[self.bfeats]
        mu = self.bid.predict(Xb) + np.array([self.alpha.get(f, 0.0) for f in Pl["firm"]])
        sg = np.array([self.sig_k.get(f, self.sigma) for f in Pl["firm"]])
        Xo = pd.DataFrame([Lrow[LET_FEATS].to_dict()])
        for f in self._ffeats():
            Xo[f] = np.nan
        Xo["nhat"] = nhat
        mo = float(self.bid.predict(Xo[self.bfeats])[0])
        return {"firms": Pl["firm"].to_numpy(), "q": q, "mu": mu, "sg": sg, "lam": lam, "mo": mo}

    def survival(self, T, firm_j, own_log_ratio):
        """P(every rival bids above x) on the grid for bidder firm_j whose own bid signal is own_log_ratio."""
        firms, q, mu, sg = T["firms"], T["q"], T["mu"], T["sg"]
        m = firms != firm_j
        if (~m).any():
            mu_j, sg_j = float(mu[~m][0]), float(sg[~m][0])
        else:
            mu_j, sg_j = T["mo"], self.sigma
        zj = (own_log_ratio - mu_j) / sg_j
        r = self.rho
        shrink = np.sqrt(max(1 - r * r, 1e-6))
        lx = np.log(GRID)[None, :]
        mu_c = mu[m] + r * zj * sg[m]
        Fk = self.Fz((lx - mu_c[:, None]) / (sg[m][:, None] * shrink))
        logS = np.log(np.clip(1 - q[m][:, None] * Fk, 1e-12, 1)).sum(0)
        Fo = self.Fz((np.log(GRID) - (T["mo"] + r * zj * self.sigma)) / (self.sigma * shrink))
        return np.exp(logS - T["lam"] * Fo)


def best_bid(S, c_ratio):
    prof = (GRID - c_ratio) * S
    prof[GRID <= c_ratio] = -1
    return GRID[int(np.argmax(prof))]


def realized(Bx, c_ratio, minrival):
    return np.where(Bx < minrival, Bx - c_ratio, 0.0)


def prep(pr: Path):
    L = pd.read_parquet(pr / "i1_lettings.parquet")
    P = pd.read_parquet(pr / "i1_pool.parquet")
    B = pd.read_parquet(pr / "txdot_bids.parquet")
    L["tgroup_c"] = L["tgroup"].astype("category").cat.codes
    L["hwy_c"] = L["hwy_class"].astype("category").cat.codes.clip(upper=250)
    L["cty"] = L["cty"].clip(lower=0, upper=254)
    P = P.merge(L[["letting_id", "date"] + LET_FEATS], on="letting_id", how="inner")
    lcols = list(dict.fromkeys(["letting_id", "tgroup_c", "n_outsiders"] + LET_FEATS))
    B = B.drop(columns=[c for c in lcols if c in B.columns and c != "letting_id"]).merge(L[lcols], on="letting_id", how="inner")
    B = B.rename(columns={"name_key": "firm"})
    B["lr"] = np.log(B["ratio"])
    B = B[B["n_bidders"] >= 2].copy()
    B["lr_ok"] = B["lr"].between(np.log(0.3), np.log(3.0))  # outlier bids stay rivals but do not train bid models
    # firm features of each actual bid (outsiders have none)
    fcols = ["letting_id", "firm"] + FIRM_FEATS
    B = B.merge(P[fcols], on=["letting_id", "firm"], how="left")
    return L, P, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--eval-start", required=True)
    ap.add_argument("--eval-end", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--m0", type=float, default=M0)
    a = ap.parse_args()
    t0 = time.time()
    pr, out = Path(a.processed), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L, P, B = prep(pr)
    te_, es, ee_ = pd.Timestamp(a.train_end), pd.Timestamp(a.eval_start), pd.Timestamp(a.eval_end)
    Ltr = L[(L["date"] <= te_) & (L["n_bidders"] >= 1)]
    Ptr = P[P["date"] <= te_]
    Btr = B[B["date"] <= te_]
    Lev = L[(L["date"] >= es) & (L["date"] <= ee_) & (L["n_bidders"] >= 2)]
    Bev = B[B["letting_id"].isin(Lev["letting_id"])].copy()
    print("train lettings", len(Ltr), "pool rows", len(Ptr), "bids", len(Btr), "| eval lettings", len(Lev), "bids", len(Bev), flush=True)

    # ---- fit framework and ablations
    variants = {
        PROPOSED: Framework(),
        "Ablation-no-participation": Framework(use_part=False),
        "Ablation-no-rival-recovery": Framework(use_recovery=False),
        "Ablation-no-backlog": Framework(use_backlog=False),
        "Ablation-no-coupling": Framework(use_coupling=False),
        "Ablation-no-affiliation": Framework(use_affil=False),
    }
    for k, v in variants.items():
        v.fit(Ptr, Ltr, Btr)
        print("fitted", k, round(time.time() - t0, 1), flush=True)
    F0 = variants[PROPOSED]

    # ---- comparators
    r_sorted = np.sort(Btr.loc[Btr["lr_ok"], "ratio"].to_numpy())
    Favg = ecdf(r_sorted)(GRID)
    navg = Ltr.groupby("tgroup_c")["n_bidders"].mean().to_dict()
    navg_all = float(Ltr["n_bidders"].mean())
    # training pairs for the ML classifier and the lowest-rival quantile model
    def pairs(Bx):
        mins = Bx.groupby("letting_id")["bid"].apply(lambda s: np.sort(s.to_numpy()))
        b1 = Bx["letting_id"].map(mins.map(lambda v: v[0]))
        b2 = Bx["letting_id"].map(mins.map(lambda v: v[1] if len(v) > 1 else np.nan))
        mr = np.where(Bx["bid"] <= b1 + 1e-6, b2, b1)
        return Bx.assign(minrival=mr / Bx["ee"], won=(Bx["rank"] == 1).astype(int))
    Btr_p = pairs(Btr)
    Btr_p = Btr_p[np.isfinite(Btr_p["minrival"]) & Btr_p["lr_ok"]]
    Bev = pairs(Bev)
    cfeats = ["lr"] + LET_FEATS + FIRM_FEATS
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=32, min_samples_leaf=40,
                                         categorical_features=[f in CAT for f in cfeats],
                                         monotonic_cst=[-1] + [0] * (len(cfeats) - 1), random_state=0).fit(Btr_p[cfeats], Btr_p["won"])
    qfeats = LET_FEATS + FIRM_FEATS
    taus = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
    qms = [hgb_reg(qfeats, loss="quantile", quantile=t).fit(Btr_p[qfeats], np.log(Btr_p["minrival"])) for t in taus]
    # GBM learner alone: framework's bid learner as an average bidder
    print("comparators fitted", round(time.time() - t0, 1), flush=True)

    rows = []
    Pev = P[P["letting_id"].isin(Lev["letting_id"])]
    Pg = dict(tuple(Pev.groupby("letting_id")))
    Bg = dict(tuple(Bev.groupby("letting_id")))
    Lix = Lev.set_index("letting_id")
    terms_cache = {}
    for n_l, lid in enumerate(Lev["letting_id"]):
        Lrow = Lix.loc[lid]
        Bl = Bg.get(lid)
        if Bl is None or len(Bl) < 2:
            continue
        Pl = Pg.get(lid, P.iloc[:0])
        tg = Lrow["tgroup_c"]
        nv = navg.get(tg, navg_all)
        S_fried = (1 - Favg) ** max(nv - 1, 0.5)
        S_gates = 1.0 / (1.0 + max(nv - 1, 0.5) * Favg / np.clip(1 - Favg, 1e-9, 1))
        vterms = {}
        for k, v in variants.items():
            if len(Pl):
                vterms[k] = v.letting_terms(Pl, Lrow)
        # lowest-rival quantiles per bidder (letting and own-firm features)
        Xq = Bl[qfeats]
        qpred = np.sort(np.column_stack([m.predict(Xq) for m in qms]), axis=1)
        # classifier on grid per bidder
        for bi, (_, b) in enumerate(Bl.iterrows()):
            c = b["bid"] / (1 + a.m0) / b["ee"]
            mr = b["minrival"]
            res = {"letting_id": lid, "firm": b["firm"], "ee": b["ee"], "c": c, "minrival": mr, "actual_ratio": b["ratio"], "won": int(b["rank"] == 1)}
            res["Actual-bid"] = float(realized(b["ratio"], c, mr))
            res["Bid-at-EE"] = float(realized(1.0, c, mr)) if 1.0 > c else 0.0
            def put(name, S):
                Bx = best_bid(S, c)
                res[name] = float(realized(Bx, c, mr))
                res[name + "__bid"] = float(Bx)
                res[name + "__pwin_actual"] = float(np.interp(b["ratio"], GRID, S))
            put("Friedman-1956", S_fried)
            put("Gates-1967", S_gates)
            Xg = pd.DataFrame(np.repeat(b[cfeats[1:]].to_frame().T.values, len(GRID), axis=0), columns=cfeats[1:])
            Xg.insert(0, "lr", np.log(GRID))
            Xg = Xg.astype(float)
            S_clf = clf.predict_proba(Xg[cfeats])[:, 1]
            put("GBM-win-probability", S_clf)
            S_q = 1 - np.interp(np.log(GRID), qpred[bi], taus, left=0.0, right=1.0)
            put("LowBid-QuantileGBM", S_q)
            own = float(np.log(c * (1 + a.m0)))
            for k, T in vterms.items():
                S = variants[k].survival(T, b["firm"], own)
                put(k, S)
            # GBM learner alone: framework bid learner as an average bidder with the average number of bidders
            if PROPOSED in vterms:
                Xo = pd.DataFrame([Lrow[LET_FEATS].to_dict()])
                for f in FIRM_FEATS:
                    Xo[f] = np.nan
                Xo["nhat"] = nv
                mo = float(F0.bid.predict(Xo[F0.bfeats])[0])
                Fo = ecdf(np.sort(F0.zsorted))((np.log(GRID) - mo) / F0.sigma)
                S_alone = (1 - Fo) ** max(nv - 1, 0.5)
                put("GBM-learner-alone", S_alone)
            res["Hindsight"] = float(max(0.0, mr - c)) if np.isfinite(mr) else 0.0
            rows.append(res)
        if n_l % 100 == 0:
            print("eval", n_l, len(rows), round(time.time() - t0, 1), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / f"i1_{a.tag}_pairs.csv", index=False)
    methods = ["Bid-at-EE", "Actual-bid", "Friedman-1956", "Gates-1967", "GBM-win-probability", "LowBid-QuantileGBM",
               "GBM-learner-alone", "Ablation-no-participation", "Ablation-no-rival-recovery", "Ablation-no-backlog",
               "Ablation-no-coupling", "Ablation-no-affiliation", PROPOSED, "Hindsight"]
    methods = [m for m in methods if m in R]
    per_let = R.groupby("letting_id")[methods].mean()
    summ = {"tag": a.tag, "train_end": a.train_end, "eval": [a.eval_start, a.eval_end], "m0": a.m0,
            "pairs": int(len(R)), "lettings": int(R["letting_id"].nunique()),
            "mean_pctEE": {m: float(100 * R[m].mean()) for m in methods}, "tests": {}}
    pvals = {}
    for m in methods:
        if m in (PROPOSED, "Hindsight"):
            continue
        d = per_let[PROPOSED] - per_let[m]
        try:
            p = float(wilcoxon(d, alternative="greater").pvalue)
        except ValueError:
            p = 1.0
        bs = [d.sample(frac=1, replace=True, random_state=int(RNG.integers(1e9))).mean() for _ in range(1000)]
        pvals[m] = p
        summ["tests"][m] = {"diff_pctEE": float(100 * d.mean()), "ci95_pctEE": [float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))],
                            "rel_gain": float(d.mean() / per_let[m].mean()) if per_let[m].mean() > 0 else None, "p_raw": p}
    # Holm
    order = sorted(pvals, key=pvals.get)
    k = len(order)
    run = 0.0
    for i, m in enumerate(order):
        run = max(run, min(1.0, (k - i) * pvals[m]))
        summ["tests"][m]["p_holm"] = run
    summ["rho"] = {k: v.rho for k, v in variants.items()}
    summ["seconds"] = round(time.time() - t0, 1)
    (out / f"i1_{a.tag}_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ["mean_pctEE"], indent=1))
    print(json.dumps({m: (round(v["diff_pctEE"], 4), round(v["p_holm"], 4)) for m, v in summ["tests"].items()}, indent=1))


if __name__ == "__main__":
    main()
