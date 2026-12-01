"""Idea 1 framework, design I1-B: rival game layer -> structural features -> distributional gap learner ->
bounded best-response markup.  Comparators share the bounded decision layer.

Usage: python 13_framework_v2.py --processed DIR --out-dir DIR --train-end 2020-12-31 --eval-start 2021-01-01 --eval-end 2021-12-31 --tag dev [--m0 0.05] [--mmax 0.20]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("m12", HERE / "12_models.py")
m12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m12)
LET_FEATS, FIRM_FEATS, BACKLOG, CAT = m12.LET_FEATS, m12.FIRM_FEATS, m12.BACKLOG, m12.CAT
hgb_cls, hgb_reg, ecdf, prep = m12.hgb_cls, m12.hgb_reg, m12.ecdf, m12.prep

PROPOSED = "RivalGap"
FULL = "Extension-rival-game-layer"
PB_LET = ["mix_market_lr"]
PB_FIRM = ["item_mix_lr", "item_cov", "item_dev"]
RECAL_DAYS = 180                           # window of opened lettings used to recalibrate the gap distribution
RECAL_KAPPA = 200.0                        # shrinkage of the recalibration map toward the identity, in pairs
NEG_RATE = 0.15                            # share of non-bidding pool rows kept to fit the participation learner
RG = np.linspace(-0.25, 0.35, 61)          # log(x / own bid) grid for structural features
TAUS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
RNG = np.random.default_rng(20261114)
SEED = 0


class Structural:
    """Rival game layer: participation learner, rival bid learner with empirical-Bayes recovery of each firm's
    markup offset and dispersion, backlog state, expected-competition coupling and affiliation."""

    def __init__(self, use_part=True, use_recovery=True, use_backlog=True, use_affil=True, use_pb=True):
        self.use_part, self.use_recovery, self.use_backlog, self.use_affil = use_part, use_recovery, use_backlog, use_affil
        self.use_pb = use_pb

    def ffeats(self):
        return [f for f in FIRM_FEATS if self.use_backlog or f not in BACKLOG] + (PB_FIRM if self.use_pb else [])

    def lfeats(self):
        return LET_FEATS + (PB_LET if self.use_pb else [])

    def fit(self, Ptr, Ltr, Btr, q_override=None):
        self.pfeats = self.lfeats() + self.ffeats()
        self.bfeats = self.lfeats() + self.ffeats() + ["nhat"]
        if self.use_part:
            y = Ptr["bid"].to_numpy()
            rng = np.random.default_rng(SEED + 7)
            keep = (y == 1) | (rng.random(len(y)) < NEG_RATE)
            w = np.where(y[keep] == 1, 1.0, 1.0 / NEG_RATE)  # inverse sampling weight keeps probabilities calibrated
            self.part = hgb_cls(self.pfeats, seed=SEED).fit(Ptr.loc[keep, self.pfeats], y[keep], sample_weight=w)
        self.out_rate = Ltr.groupby("tgroup_c")["n_outsiders"].mean().to_dict()
        self.out_rate_all = float(Ltr["n_outsiders"].mean())
        self.navg = Ltr.groupby("tgroup_c")["n_bidders"].mean().to_dict()
        self.navg_all = float(Ltr["n_bidders"].mean())
        q = q_override if q_override is not None else self.q_of(Ptr, Ltr)
        nhat = pd.Series(q, index=Ptr.index).groupby(Ptr["letting_id"]).sum()
        Bf = Btr[Btr["lr_ok"]]
        Bf = Bf.assign(nhat=Bf["letting_id"].map(nhat).fillna(0) + Bf["tgroup_c"].map(self.out_rate).fillna(self.out_rate_all))
        X, y = Bf[self.bfeats], Bf["lr"].to_numpy()
        self.bid = m12.hgb_reg(self.bfeats, seed=SEED).fit(X, y)
        res = np.zeros(len(Bf))
        for tr, te in GroupKFold(n_splits=3).split(X, y, Bf["letting_id"]):
            mm = m12.hgb_reg(self.bfeats, seed=SEED + 1).fit(X.iloc[tr], y[tr])
            res[te] = y[te] - mm.predict(X.iloc[te])
        self.sigma = float(np.std(res))
        g = pd.DataFrame({"firm": Bf["firm"].to_numpy(), "e": res, "l": Bf["letting_id"].to_numpy()})
        if self.use_recovery:
            st = g.groupby("firm")["e"].agg(["mean", "var", "count"])
            st["alpha"] = st["count"] / (st["count"] + 8.0) * st["mean"]
            st["s2"] = (st["count"] * st["var"].fillna(self.sigma ** 2) + 8.0 * self.sigma ** 2) / (st["count"] + 8.0)
            self.alpha, self.sig_k = st["alpha"].to_dict(), np.sqrt(st["s2"]).to_dict()
            z = (g["e"] - g["firm"].map(self.alpha)) / g["firm"].map(self.sig_k)
        else:
            self.alpha, self.sig_k = {}, {}
            z = g["e"] / self.sigma
        self.Fz = ecdf(np.sort(z.to_numpy()))
        zz = pd.DataFrame({"l": g["l"], "z": z.to_numpy()})
        kk = zz.groupby("l").size()
        kk = kk[kk >= 2]
        zz = zz[zz["l"].isin(kk.index)]
        gm = zz.groupby("l")["z"].transform("mean")
        msb = ((zz.groupby("l")["z"].mean() - zz["z"].mean()) ** 2 * kk).sum() / (len(kk) - 1)
        msw = ((zz["z"] - gm) ** 2).sum() / (len(zz) - len(kk))
        n0 = (len(zz) - (kk ** 2).sum() / len(zz)) / (len(kk) - 1)
        self.rho_est = float((msb - msw) / (msb + (n0 - 1) * msw))
        self.rho = self.rho_est if self.use_affil else 0.0
        return self

    def q_of(self, Pl, Lrows):
        if self.use_part:
            return self.part.predict_proba(Pl[self.pfeats])[:, 1]
        tg = Pl["letting_id"].map(Lrows.set_index("letting_id")["tgroup_c"])
        nav = tg.map(self.navg).fillna(self.navg_all)
        lam = tg.map(self.out_rate).fillna(self.out_rate_all)
        npool = Pl.groupby("letting_id")["firm"].transform("size")
        return np.clip((nav - 1 - lam) / npool, 0.001, 0.9).to_numpy()

    def letting(self, Pl, Lrow, q):
        lam = self.out_rate.get(Lrow["tgroup_c"], self.out_rate_all)
        nhat = float(q.sum()) + lam
        mu = self.bid.predict(Pl.assign(nhat=nhat)[self.bfeats]) + np.array([self.alpha.get(f, 0.0) for f in Pl["firm"]])
        sg = np.array([self.sig_k.get(f, self.sigma) for f in Pl["firm"]])
        Xo = pd.DataFrame([Lrow[self.lfeats()].to_dict()])
        for f in self.ffeats():
            Xo[f] = np.nan
        Xo["nhat"] = nhat
        mo = float(self.bid.predict(Xo[self.bfeats])[0])
        return {"firms": Pl["firm"].to_numpy(), "q": q, "mu": mu, "sg": sg, "lam": lam, "mo": mo}

    def features(self, T, firm_j, own_lr):
        """Structural survival of bidder j on the relative grid and the features read from it."""
        firms, q, mu, sg = T["firms"], T["q"], T["mu"], T["sg"]
        m = firms != firm_j
        if (~m).any():
            mu_j, sg_j = float(mu[~m][0]), float(sg[~m][0])
        else:
            mu_j, sg_j = T["mo"], self.sigma
        zj = (own_lr - mu_j) / sg_j
        r = self.rho
        sh = np.sqrt(max(1 - r * r, 1e-6))
        lx = (own_lr + RG)[None, :]
        Fk = self.Fz((lx - (mu[m] + r * zj * sg[m])[:, None]) / (sg[m][:, None] * sh))
        logS = np.log(np.clip(1 - q[m][:, None] * Fk, 1e-12, 1)).sum(0)
        Fo = self.Fz(((own_lr + RG) - (T["mo"] + r * zj * self.sigma)) / (self.sigma * sh))
        S = np.exp(logS - T["lam"] * Fo)
        i0 = int(np.argmin(np.abs(RG)))
        med = float(np.interp(0.5, S[::-1], RG[::-1])) if S[0] >= 0.5 >= S[-1] else (RG[0] if S[0] < 0.5 else RG[-1])

        def lg(p):
            p = min(max(p, 1e-4), 1 - 1e-4)
            return float(np.log(p / (1 - p)))
        return {"s_own": lg(S[i0]), "s_m5": lg(float(np.interp(-0.05, RG, S))), "s_p5": lg(float(np.interp(0.05, RG, S))),
                "s_p10": lg(float(np.interp(0.10, RG, S))), "s_med": med, "exp_rivals": float(q[m].sum() + T["lam"]),
                "q_max": float(q[m].max()) if m.any() else 0.0, "z_own": float(zj),
                "mu_min_rival": float(np.min(mu[m] - np.log(np.clip(q[m], 1e-3, 1)) * 0.0)) if m.any() else T["mo"]}, S


SFEATS = ["s_own", "s_m5", "s_p5", "s_p10", "s_med", "exp_rivals", "q_max", "z_own", "mu_min_rival"]


def pair_frame(Bx):
    mins = Bx.groupby("letting_id")["bid"].apply(lambda s: np.sort(s.to_numpy()))
    b1 = Bx["letting_id"].map(mins.map(lambda v: v[0]))
    b2 = Bx["letting_id"].map(mins.map(lambda v: v[1] if len(v) > 1 else np.nan))
    mr = np.where(Bx["bid"] <= b1 + 1e-6, b2, b1)
    return Bx.assign(minrival=mr / Bx["ee"], won=(Bx["rank"] == 1).astype(int))


def structural_rows(S: Structural, L, P, B, lettings, q_all=None):
    """Structural features for every bidder of the given lettings (model S already fitted).
    Participation and bid predictions are made in one batch over all pool rows, then grouped by letting."""
    lettings = list(lettings)
    Ps = P[P["letting_id"].isin(lettings)]
    Bs = B[B["letting_id"].isin(lettings)]
    if len(Ps) == 0:
        return pd.DataFrame(columns=SFEATS)
    Lix = L.set_index("letting_id")
    q = S.q_of(Ps, L)
    qs = pd.Series(q, index=Ps.index)
    lam = Ps["letting_id"].map(Lix["tgroup_c"]).map(S.out_rate).fillna(S.out_rate_all)
    nhat = qs.groupby(Ps["letting_id"]).sum() + Ps.groupby("letting_id")["letting_id"].first().map(Lix["tgroup_c"]).map(S.out_rate).fillna(S.out_rate_all)
    mu = S.bid.predict(Ps.assign(nhat=Ps["letting_id"].map(nhat))[S.bfeats]) + Ps["firm"].map(S.alpha).fillna(0.0).to_numpy()
    sg = Ps["firm"].map(S.sig_k).fillna(S.sigma).to_numpy()
    ul = [l for l in lettings if l in nhat.index]
    Xo = Lix.loc[ul, S.lfeats()].copy()
    for f in S.ffeats():
        Xo[f] = np.nan
    Xo["nhat"] = nhat.loc[ul].to_numpy()
    mo = pd.Series(S.bid.predict(Xo[S.bfeats]), index=ul)
    pos = Ps.groupby("letting_id").indices
    firms_all = Ps["firm"].to_numpy()
    rows = []
    for lid, Bl in Bs.groupby("letting_id"):
        if lid not in pos or len(Bl) < 2:
            continue
        ii = pos[lid]
        T = {"firms": firms_all[ii], "q": q[ii], "mu": mu[ii], "sg": sg[ii], "lam": float(lam.iloc[ii[0]]), "mo": float(mo[lid])}
        for idx, f_, rt in zip(Bl.index, Bl["firm"], Bl["ratio"]):
            f, _ = S.features(T, f_, float(np.log(rt)))
            f["row"] = idx
            rows.append(f)
    return pd.DataFrame(rows).set_index("row")


def oof_structural(variant_kw, L, P, B, Ltr, Ptr, Btr):
    """Out-of-fold structural features for training pairs (3 letting folds)."""
    lets = np.array(sorted(Btr["letting_id"].unique()))
    out = []
    folds = GroupKFold(n_splits=3).split(lets, groups=lets)
    for k, (tr, te) in enumerate(folds):
        trl, tel = set(lets[tr]), lets[te]
        S = Structural(**variant_kw).fit(Ptr[Ptr["letting_id"].isin(trl)], Ltr[Ltr["letting_id"].isin(trl)], Btr[Btr["letting_id"].isin(trl)])
        out.append(structural_rows(S, L, P, B, list(tel)))
    return pd.concat(out)


BAGS = 1


def _fit_one(feats, Xv, y, tau, seed):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        m = m12.hgb_reg(feats, loss="quantile", quantile=tau, seed=seed)
        X = pd.DataFrame(Xv, columns=feats)
        return m.fit(X, y)


N_JOBS = 10


class GapLearner:
    """Distributional learner of g = log(lowest rival bid / own bid) by quantile gradient boosting, bagged over
    letting-level bootstrap samples (quantiles averaged across bags); models are fitted in parallel processes."""

    def __init__(self, feats):
        self.feats = feats

    def fit(self, D):
        from joblib import Parallel, delayed
        y = np.log(D["minrival"] / D["ratio"]).to_numpy()
        lets = D["letting_id"].to_numpy()
        order = np.argsort(lets, kind="stable")
        ul, starts = np.unique(lets[order], return_index=True)
        groups = np.split(order, starts[1:])
        Xv = D[self.feats].to_numpy(dtype=float)
        jobs = []
        for b in range(BAGS):
            if BAGS == 1:
                idx = np.arange(len(D))
            else:
                rng = np.random.default_rng(1000 + b)
                pick = rng.integers(0, len(groups), len(groups))
                idx = np.concatenate([groups[i] for i in pick])
            for t in TAUS:
                jobs.append((b, t, idx))
        fitted = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(_fit_one)(self.feats, Xv[idx], y[idx], t, SEED + b) for b, t, idx in jobs)
        self.bags = [fitted[b * len(TAUS):(b + 1) * len(TAUS)] for b in range(BAGS)]
        return self

    def quantiles(self, D):
        X = D[self.feats].astype(float)
        qs = [np.sort(np.column_stack([m.predict(X) for m in ms]), axis=1) for ms in self.bags]
        return np.mean(qs, axis=0)


THRESH = np.array([-0.10, -0.07, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.13, 0.16, 0.20])


class GapDR:
    """Decision-focused distribution regression of the rival gap: one monotone boosted classifier of
    P(g > t | features, t) over thresholds t that span the markup decision range."""

    def __init__(self, feats):
        self.feats = feats

    def _expand(self, D, thr):
        rep = D.loc[D.index.repeat(len(thr)), self.feats].reset_index(drop=True)
        rep["thr"] = np.tile(thr, len(D))
        return rep

    def fit(self, D):
        y = np.log(D["minrival"] / D["ratio"]).to_numpy()
        X = self._expand(D, THRESH)
        lab = (np.repeat(y, len(THRESH)) > X["thr"].to_numpy()).astype(int)
        cols = self.feats + ["thr"]
        self.clf = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=48, min_samples_leaf=60,
                                                  l2_regularization=1.0, categorical_features=[f in CAT for f in cols],
                                                  monotonic_cst=[0] * len(self.feats) + [-1], random_state=SEED,
                                                  early_stopping=True, validation_fraction=0.1).fit(X[cols], lab)
        return self

    def survival(self, D, g):
        X = self._expand(D, THRESH)
        p = self.clf.predict_proba(X[self.feats + ["thr"]])[:, 1].reshape(len(D), len(THRESH))
        p = np.minimum.accumulate(p, axis=1)  # enforce non-increasing in the threshold
        return np.array([np.interp(g, THRESH, p[i]) for i in range(len(D))])


def survival_matrix(Q, G):
    """Vectorized P(gap > g) for sorted quantile rows Q (n x K) at points G (n x M, or M shared by all rows); linear
    between knots, 0 below the lowest knot and 1 above the highest for the CDF (np.interp with left=0, right=1)."""
    T = np.asarray(TAUS, dtype=float)
    n, K = Q.shape
    if np.ndim(G) == 1:
        G = np.broadcast_to(np.asarray(G, dtype=float), (n, len(G)))
    idx = (Q[:, None, :] <= G[:, :, None]).sum(-1)
    lo = np.clip(idx - 1, 0, K - 1)
    hi = np.clip(idx, 0, K - 1)
    rows = np.arange(n)[:, None]
    qlo, qhi = Q[rows, lo], Q[rows, hi]
    span = qhi - qlo
    frac = np.where(span > 0, (G - qlo) / np.where(span > 0, span, 1.0), 0.0)
    F = T[lo] + frac * (T[hi] - T[lo])
    F = np.where(idx == 0, 0.0, np.where(idx >= K, 1.0, F))
    return 1.0 - F


def survival_from_quantiles(qrow, g):
    """P(gap > g) from sorted quantiles with linear tails."""
    F = np.interp(g, qrow, TAUS, left=0.0, right=1.0)
    return 1.0 - F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--eval-start", required=True)
    ap.add_argument("--eval-end", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--m0", type=float, default=0.05)
    ap.add_argument("--mmax", type=float, default=0.20)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--learner", choices=["quantile", "dr"], default="quantile")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--bags", type=int, default=1)
    ap.add_argument("--no-extension", action="store_true")
    ap.add_argument("--recal", action="store_true", help="make the recalibrated curve the proposed method")
    a = ap.parse_args()
    t0 = time.time()
    global BAGS
    BAGS = a.bags
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L, P, B = prep(Path(a.processed))
    pb = pd.read_parquet(Path(a.processed) / "i1_pool_pb.parquet", columns=["letting_id", "firm"] + PB_FIRM)
    lpb = pd.read_parquet(Path(a.processed) / "i1_lettings_pb.parquet", columns=["letting_id"] + PB_LET)
    P = P.merge(pb, on=["letting_id", "firm"], how="left").merge(lpb, on="letting_id", how="left")
    P.index = range(len(P))
    L = L.merge(lpb, on="letting_id", how="left")
    B = B.merge(pb, on=["letting_id", "firm"], how="left").merge(lpb, on="letting_id", how="left")
    te_, es, ee_ = pd.Timestamp(a.train_end), pd.Timestamp(a.eval_start), pd.Timestamp(a.eval_end)
    Ltr, Ptr, Btr = L[L["date"] <= te_], P[P["date"] <= te_], B[B["date"] <= te_]
    Lev = L[(L["date"] >= es) & (L["date"] <= ee_) & (L["n_bidders"] >= 2)]
    Btr_p = pair_frame(Btr)
    Btr_p = Btr_p[np.isfinite(Btr_p["minrival"]) & Btr_p["lr_ok"]]
    Bev = pair_frame(B[B["letting_id"].isin(Lev["letting_id"])])
    Bev = Bev[np.isfinite(Bev["minrival"])]
    print("train pairs", len(Btr_p), "eval pairs", len(Bev), "eval lettings", Bev["letting_id"].nunique(), flush=True)
    base = LET_FEATS + FIRM_FEATS + ["lr"]
    variants = {} if a.no_extension else {FULL: dict()}
    if a.variants != "all":
        variants = {k: v for k, v in variants.items() if k in a.variants.split(",")}
    Learner = GapDR if a.learner == "dr" else GapLearner
    cache = Path(a.cache_dir) if a.cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    learners, structs, ev_feats = {}, {}, {}
    for name, kw in variants.items():
        if kw.get("use_struct", True) is False:
            feats = base + PB_LET + PB_FIRM
            learners[name] = Learner(feats).fit(Btr_p)
            print("fitted", name, "(no rival game layer)", round(time.time() - t0, 1), flush=True)
            continue
        key = f"{'RivalGap-Markup' if name == FULL else name}_v3_{a.train_end}"
        fo = cache / f"oof_{key}.parquet" if cache else None
        fe = cache / f"ev_{key}_{a.eval_start}_{a.eval_end}.parquet" if cache else None
        if fo is not None and fo.exists():
            oof = pd.read_parquet(fo)
        else:
            oof = oof_structural(kw, L, P, B, Ltr, Ptr, Btr)
            if fo is not None:
                oof.to_parquet(fo)
        D = Btr_p.join(oof, how="inner")
        feats = [f for f in base if kw.get("use_backlog", True) or f not in BACKLOG] + SFEATS
        if kw.get("use_pb", True):
            feats = feats + PB_LET + PB_FIRM
        learners[name] = Learner(feats).fit(D)
        need_struct = not (fe is not None and fe.exists()) or name == FULL
        if need_struct:
            structs[name] = Structural(**kw).fit(Ptr, Ltr, Btr)
        if fe is not None and fe.exists():
            ev_feats[name] = pd.read_parquet(fe)
        else:
            ev_feats[name] = structural_rows(structs[name], L, P, B, list(Lev["letting_id"]))
            if fe is not None:
                ev_feats[name].to_parquet(fe)
        print("fitted", name, "train pairs with features", len(D), round(time.time() - t0, 1), flush=True)
    gap_core = Learner(base).fit(Btr_p)
    level_feats = LET_FEATS + FIRM_FEATS
    level_target = Learner(level_feats)
    _D = Btr_p.copy()
    _D["ratio"] = 1.0  # level target: log(lowest rival ratio) with the same bagged quantile learner, no own-bid conditioning
    level_target.fit(_D)
    # out-of-sample PIT values for the last RECAL_DAYS of training (models refitted without those lettings)
    tail_start = te_ - pd.Timedelta(days=RECAL_DAYS)
    D_early, D_tail = Btr_p[Btr_p["date"] <= tail_start], Btr_p[Btr_p["date"] > tail_start]
    gap_early = Learner(base).fit(D_early)
    _De = D_early.copy()
    _De["ratio"] = 1.0
    level_early = Learner(level_feats).fit(_De)
    g_tail = np.log(D_tail["minrival"] / D_tail["ratio"]).to_numpy()
    u_tail_gap = 1 - survival_matrix(gap_early.quantiles(D_tail), g_tail[:, None])[:, 0]
    u_tail_lev = 1 - survival_matrix(level_early.quantiles(D_tail), np.log(D_tail["minrival"].to_numpy())[:, None])[:, 0]
    d_tail = D_tail["date"].to_numpy()
    print("recalibration tail pairs", len(D_tail), round(time.time() - t0, 1), flush=True)
    # established comparators
    Favg = ecdf(np.sort(Btr.loc[Btr["lr_ok"], "ratio"].to_numpy()))
    navg = Ltr.groupby("tgroup_c")["n_bidders"].mean().to_dict()
    navg_all = float(Ltr["n_bidders"].mean())
    cfeats = ["lr"] + LET_FEATS + FIRM_FEATS
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=32, min_samples_leaf=40,
                                         categorical_features=[f in CAT for f in cfeats], monotonic_cst=[-1] + [0] * (len(cfeats) - 1),
                                         random_state=SEED).fit(Btr_p[cfeats], Btr_p["won"])
    qfeats = LET_FEATS + FIRM_FEATS
    lowq = [m12.hgb_reg(qfeats, loss="quantile", quantile=t, seed=SEED).fit(Btr_p[qfeats], np.log(Btr_p["minrival"])) for t in TAUS]
    print("comparators fitted", round(time.time() - t0, 1), flush=True)
    print("eval structural features ready", round(time.time() - t0, 1), flush=True)
    mk = np.linspace(0.0, a.mmax, 201)
    R = Bev[["letting_id", "firm", "ee", "ratio", "minrival", "won", "tgroup_c"]].copy()
    R["c"] = R["ratio"] / (1 + a.m0)
    cR = R["c"].to_numpy()[:, None]
    X = cR * (1 + mk)[None, :]                       # candidate bids (ratio to EE) per pair
    gx = np.log((1 + mk) / (1 + a.m0))[None, :]      # log(candidate / own planned bid)

    WIN = (X < R["minrival"].to_numpy()[:, None]).astype(float)   # win indicator at each candidate bid

    curves = {}

    def decide(name, Smat):
        if name in (PROPOSED, "Friedman-1956", "Gates-1967", "GBM-win-probability", "LowBid-QuantileGBM", "Ablation-level-target", "Ablation-no-recalibration", "Extension-recalibration"):
            curves[name] = Smat.astype(np.float32)
        R[name + "__brier"] = ((Smat - WIN) ** 2).mean(1)
        prof = (X - cR) * Smat
        j = np.argmax(prof, axis=1)
        Bx = X[np.arange(len(X)), j]
        R[name] = np.where(Bx < R["minrival"].to_numpy(), Bx - cR[:, 0], 0.0)
        R[name + "__mk"] = mk[j]
        R[name + "__pwin_planned"] = np.interp(0.0, np.log((1 + mk) / (1 + a.m0)), Smat.mean(0)) if False else Smat[:, int(np.argmin(np.abs(mk - a.m0)))]

    R["Actual-bid"] = np.where(R["won"] == 1, R["ratio"] - R["c"], 0.0)
    R["Bid-at-EE"] = np.where((1.0 < R["minrival"]) & (1.0 > R["c"]), 1.0 - R["c"], 0.0)
    R["Hindsight"] = np.clip(np.minimum(R["minrival"], R["c"] * (1 + a.mmax)) - R["c"], 0, None)
    nv = R["tgroup_c"].map(navg).fillna(navg_all).to_numpy()[:, None]
    Fx = Favg(X)
    decide("Friedman-1956", (1 - Fx) ** np.maximum(nv - 1, 0.5))
    decide("Gates-1967", 1.0 / (1.0 + np.maximum(nv - 1, 0.5) * Fx / np.clip(1 - Fx, 1e-9, 1)))
    # GBM win-probability classifier evaluated on each pair's candidate bids
    Bf = Bev.loc[R.index]
    base_c = Bf[cfeats].to_numpy(dtype=float)
    rep = np.repeat(base_c, X.shape[1], axis=0)
    rep[:, 0] = np.log(X).ravel()
    S_clf = clf.predict_proba(pd.DataFrame(rep, columns=cfeats))[:, 1].reshape(X.shape)
    decide("GBM-win-probability", S_clf)
    qlow = np.sort(np.column_stack([m.predict(Bf[qfeats]) for m in lowq]), axis=1)
    S_low = survival_matrix(qlow, np.log(X))
    decide("LowBid-QuantileGBM", S_low)
    pinball = {}
    gtrue = np.log(Bf["minrival"] / Bf["ratio"]).to_numpy()

    def surv(learner, Dx, name=None):
        if isinstance(learner, GapDR):
            return learner.survival(Dx, gx[0])
        qv = learner.quantiles(Dx)
        if name:
            e = gtrue[:, None] - qv
            pinball[name] = float(np.mean(np.maximum(np.array(TAUS) * e, (np.array(TAUS) - 1) * e)))
        return survival_matrix(qv, gx[0])
    qcore = gap_core.quantiles(Bf.assign(lr=np.log(Bf["ratio"])))
    qlev = level_target.quantiles(Bf)
    d_ev = Bf["date"].to_numpy()
    g_ev = np.log(Bf["minrival"] / Bf["ratio"]).to_numpy()
    u_ev_gap = 1 - survival_matrix(qcore, g_ev[:, None])[:, 0]
    u_ev_lev = 1 - survival_matrix(qlev, np.log(Bf["minrival"].to_numpy())[:, None])[:, 0]

    def recalibrate(S, u_tail, u_ev):
        """Rolling recalibration: map the model CDF through the shrunk empirical CDF of the PIT values of pairs
        from lettings opened in the RECAL_DAYS before each letting date (outcomes known at decision time)."""
        pool_d = np.concatenate([d_tail, d_ev])
        pool_u = np.concatenate([u_tail, u_ev])
        F = 1.0 - S
        Fn = F.copy()
        for dt in np.unique(d_ev):
            w = (pool_d < dt) & (pool_d >= dt - np.timedelta64(RECAL_DAYS, "D"))
            uu = np.sort(pool_u[w])
            n = len(uu)
            rows = d_ev == dt
            if n == 0:
                continue
            Hn = np.searchsorted(uu, F[rows], side="right") / n
            Fn[rows] = (n * Hn + RECAL_KAPPA * F[rows]) / (n + RECAL_KAPPA)
        return 1.0 - Fn
    S_core = survival_matrix(qcore, gx[0])
    e_ = gtrue[:, None] - qcore
    pinball[PROPOSED] = float(np.mean(np.maximum(np.array(TAUS) * e_, (np.array(TAUS) - 1) * e_)))
    S_lev = survival_matrix(qlev, np.log(X))
    if a.recal:
        decide(PROPOSED, recalibrate(S_core, u_tail_gap, u_ev_gap))
        decide("Ablation-no-recalibration", S_core)
        decide("Ablation-level-target", recalibrate(S_lev, u_tail_lev, u_ev_lev))
    else:
        decide(PROPOSED, S_core)
        decide("Extension-recalibration", recalibrate(S_core, u_tail_gap, u_ev_gap))
        decide("Ablation-level-target", S_lev)
    np.save(out / f"i1b_{a.tag}_qcore.npy", qcore)

    def eval_setting(m0s, mmaxs):
        """Re-evaluate the fitted methods under another assumed markup and markup bound (sensitivity)."""
        mk_ = np.linspace(0.0, mmaxs, 201)
        c_ = R["ratio"].to_numpy() / (1 + m0s)
        cR_ = c_[:, None]
        X_ = cR_ * (1 + mk_)[None, :]
        mr = R["minrival"].to_numpy()

        def dec(S):
            j = np.argmax((X_ - cR_) * S, axis=1)
            Bx = X_[np.arange(len(X_)), j]
            return np.where(Bx < mr, Bx - c_, 0.0)
        res = {"Actual-bid": np.where(R["won"].to_numpy() == 1, R["ratio"].to_numpy() - c_, 0.0),
               "Bid-at-EE": np.where((1.0 < mr) & (1.0 > c_), 1.0 - c_, 0.0)}
        F_ = Favg(X_)
        res["Friedman-1956"] = dec((1 - F_) ** np.maximum(nv - 1, 0.5))
        res["Gates-1967"] = dec(1.0 / (1.0 + np.maximum(nv - 1, 0.5) * F_ / np.clip(1 - F_, 1e-9, 1)))
        rep_ = np.repeat(base_c, X_.shape[1], axis=0)
        rep_[:, 0] = np.log(X_).ravel()
        res["GBM-win-probability"] = dec(clf.predict_proba(pd.DataFrame(rep_, columns=cfeats))[:, 1].reshape(X_.shape))
        res["LowBid-QuantileGBM"] = dec(survival_matrix(qlow, np.log(X_)))
        Sl_ = survival_matrix(qlev, np.log(X_))
        Sc_ = survival_matrix(qcore, np.log((1 + mk_) / (1 + m0s)))
        if a.recal:
            res["Ablation-level-target"] = dec(recalibrate(Sl_, u_tail_lev, u_ev_lev))
            res["Ablation-no-recalibration"] = dec(Sc_)
            res[PROPOSED] = dec(recalibrate(Sc_, u_tail_gap, u_ev_gap))
        else:
            res["Ablation-level-target"] = dec(Sl_)
            res["Extension-recalibration"] = dec(recalibrate(Sc_, u_tail_gap, u_ev_gap))
            res[PROPOSED] = dec(Sc_)
        D_ = pd.DataFrame(res, index=R.index).assign(letting_id=R["letting_id"].to_numpy())
        per_ = D_.groupby("letting_id").mean()
        out_ = {"m0": m0s, "mmax": mmaxs, "mean_pctEE": {k: float(100 * v.mean()) for k, v in res.items()}, "p_holm": {}}
        ps_ = {}
        for k in res:
            if k == PROPOSED:
                continue
            try:
                ps_[k] = float(wilcoxon(per_[PROPOSED] - per_[k], alternative="greater").pvalue)
            except ValueError:
                ps_[k] = 1.0
        order_ = sorted(ps_, key=ps_.get)
        run_ = 0.0
        for i_, k in enumerate(order_):
            run_ = max(run_, min(1.0, (len(order_) - i_) * ps_[k]))
            out_["p_holm"][k] = run_
        return out_
    sensitivity = [eval_setting(m0s, mmaxs) for m0s, mmaxs in [(0.03, 0.20), (0.08, 0.20), (0.05, 0.15), (0.05, 0.30), (0.05, 1.00)]]
    print("sensitivity done", round(time.time() - t0, 1), flush=True)
    for name, kw in variants.items():
        Df = Bf if name not in ev_feats else Bf.join(ev_feats[name], how="left")
        decide(name, surv(learners[name], Df, name))
        if name == FULL:
            # sensitivity of the shared decision layer: the same curve searched over markups up to 100%: the same win-probability curve searched over markups up to 100%
            mkw = np.linspace(0.0, 1.0, 501)
            Xw = cR * (1 + mkw)[None, :]
            Sw = survival_matrix(learners[name].quantiles(Df), np.log((1 + mkw) / (1 + a.m0)))
            jw = np.argmax((Xw - cR) * Sw, axis=1)
            Bw = Xw[np.arange(len(Xw)), jw]
            R["Sensitivity-full-unbounded"] = np.where(Bw < R["minrival"].to_numpy(), Bw - cR[:, 0], 0.0)
            R["Sensitivity-full-unbounded__mk"] = mkw[jw]
        if name == FULL:
            # rival game layer read directly: its own survival curve read on the decision grid
            Ss = np.zeros_like(X)
            Lix = L.set_index("letting_id")
            Pg = dict(tuple(P[P["letting_id"].isin(Lev["letting_id"])].groupby("letting_id")))
            for lid, idxs in R.groupby("letting_id").groups.items():
                Pl = Pg.get(lid)
                if Pl is None:
                    continue
                T = structs[name].letting(Pl, Lix.loc[lid], structs[name].q_of(Pl, L))
                for idx in idxs:
                    ii = R.index.get_loc(idx)
                    _, S = structs[name].features(T, R.at[idx, "firm"], float(np.log(R.at[idx, "ratio"])))
                    Ss[ii] = np.interp(gx[0], RG, S)
            decide("Extension-rival-game-layer-alone", Ss)
    # validation layer of the rival game layer on the evaluation lettings
    diag = {}
    if FULL in structs:
        from sklearn.metrics import roc_auc_score
        Sx = structs[FULL]
        Pe = P[P["letting_id"].isin(Lev["letting_id"])]
        qe = Sx.q_of(Pe, L)
        diag["participation_auc"] = float(roc_auc_score(Pe["bid"], qe))
        nexp = pd.Series(qe, index=Pe.index).groupby(Pe["letting_id"]).sum() + Pe.groupby("letting_id")["letting_id"].first().map(L.set_index("letting_id")["tgroup_c"]).map(Sx.out_rate).fillna(Sx.out_rate_all)
        nact = Lev.set_index("letting_id")["n_bidders"].reindex(nexp.index)
        diag["expected_bidders_mean"] = float(nexp.mean())
        diag["actual_bidders_mean"] = float(nact.mean())
        diag["bidders_corr"] = float(np.corrcoef(nexp, nact)[0, 1])
        diag["bidders_mae"] = float((nexp - nact).abs().mean())
        Be = B[B["letting_id"].isin(Lev["letting_id"]) & B["lr_ok"]]
        nh = Be["letting_id"].map(nexp)
        mu_e = Sx.bid.predict(Be.assign(nhat=nh)[Sx.bfeats]) + Be["firm"].map(Sx.alpha).fillna(0.0).to_numpy()
        diag["bid_mae_log"] = float(np.mean(np.abs(Be["lr"].to_numpy() - mu_e)))
        diag["bid_r2_log"] = float(1 - np.var(Be["lr"].to_numpy() - mu_e) / np.var(Be["lr"].to_numpy()))
        diag["rho"] = float(Sx.rho)
        pw = R[PROPOSED + "__pwin_planned"].to_numpy()
        diag["pwin_planned_mean"] = float(pw.mean())
        diag["win_rate_planned"] = float(R["won"].mean())
        dec = pd.qcut(pw, 10, labels=False, duplicates="drop")
        diag["calibration_deciles"] = [[float(pw[dec == k].mean()), float(R["won"].to_numpy()[dec == k].mean()), int((dec == k).sum())] for k in np.unique(dec)]
        diag["brier_planned"] = float(np.mean((pw - R["won"].to_numpy()) ** 2))
    R.to_csv(out / f"i1b_{a.tag}_pairs.csv")
    np.savez_compressed(out / f"i1b_{a.tag}_curves.npz", mk=mk, c=R["c"].to_numpy(), index=R.index.to_numpy(),
                        **{k.replace("-", "_"): v for k, v in curves.items()})
    methods = ["Bid-at-EE", "Actual-bid", "Friedman-1956", "Gates-1967", "GBM-win-probability", "LowBid-QuantileGBM",
               "Ablation-level-target", "Ablation-no-recalibration", "Extension-recalibration", "Extension-rival-game-layer-alone", FULL, PROPOSED, "Hindsight"]
    methods = [m for m in methods if m in R]
    per = R.groupby("letting_id")[methods].mean()
    summ = {"tag": a.tag, "learner": a.learner, "train_end": a.train_end, "eval": [a.eval_start, a.eval_end], "m0": a.m0, "mmax": a.mmax,
            "pairs": int(len(R)), "lettings": int(R["letting_id"].nunique()),
            "rho": {k: v.rho for k, v in structs.items()},
            "mean_pctEE": {m: float(100 * R[m].mean()) for m in methods},
            "median_markup": {m: float(R[m + "__mk"].median()) for m in methods if m + "__mk" in R},
            "win_rate": {m: float((R[m] > 0).mean()) for m in methods}, "tests": {}}
    pv = {}
    for m in methods:
        if m in (PROPOSED, "Hindsight"):
            continue
        d = per[PROPOSED] - per[m]
        try:
            p = float(wilcoxon(d, alternative="greater").pvalue)
        except ValueError:
            p = 1.0
        bs = [d.sample(frac=1, replace=True, random_state=int(RNG.integers(1e9))).mean() for _ in range(2000)]
        pv[m] = p
        summ["tests"][m] = {"diff_pctEE": float(100 * d.mean()), "ci95_pctEE": [float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))],
                            "rel_gain": float(d.mean() / per[m].mean()) if per[m].mean() > 0 else None, "p_raw": p}
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, m in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[m]))
        summ["tests"][m]["p_holm"] = run
    summ["gap_pinball_loss"] = pinball
    summ["sensitivity"] = sensitivity
    summ["diagnostics"] = diag
    summ["brier"] = {m: float(R[m + "__brier"].mean()) for m in methods if m + "__brier" in R}
    perb = R.groupby("letting_id")[[m + "__brier" for m in methods if m + "__brier" in R]].mean()
    pb_ = {}
    for m in methods:
        if m in (PROPOSED, "Hindsight") or m + "__brier" not in R:
            continue
        d = perb[m + "__brier"] - perb[PROPOSED + "__brier"]
        try:
            pb_[m] = float(wilcoxon(d, alternative="greater").pvalue)
        except ValueError:
            pb_[m] = 1.0
    order = sorted(pb_, key=pb_.get)
    run = 0.0
    summ["brier_tests"] = {}
    for i, m in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pb_[m]))
        summ["brier_tests"][m] = {"diff": float(summ["brier"][m] - summ["brier"][PROPOSED]), "p_holm": run}
    summ["bags"] = BAGS
    summ["seconds"] = round(time.time() - t0, 1)
    (out / f"i1b_{a.tag}_summary.json").write_text(json.dumps(summ, indent=1))
    for m in methods:
        print(f"{m:34s} {summ['mean_pctEE'][m]:7.3f}  win {summ['win_rate'][m]:.3f}  mk {summ['median_markup'].get(m, float('nan')):.3f}")
    print("pinball", json.dumps({k: round(v, 5) for k, v in pinball.items()}))
    print("brier", json.dumps({k: round(v, 5) for k, v in summ["brier"].items()}))
    for m, v in summ["tests"].items():
        print(f"vs {m:31s} diff {v['diff_pctEE']:7.3f} [{v['ci95_pctEE'][0]:.3f}, {v['ci95_pctEE'][1]:.3f}] holm {v['p_holm']:.4f}")


if __name__ == "__main__":
    main()
