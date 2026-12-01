"""Pool the pairs of several evaluation runs and write one summary (same format as 13_framework_v2 summaries).

Usage: python 17_pool_summary.py --pairs a_pairs.csv --pairs b_pairs.csv --tag dev_pooled --out-dir DIR
Holm adjustment runs across the rivals (naive, practice, established alternatives) and, separately, across the
ablation and extensions, for each metric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, wilcoxon

PROPOSED = "RivalGap"
RIVALS = ["Bid-at-EE", "Actual-bid", "Friedman-1956", "Gates-1967", "GBM-win-probability", "LowBid-QuantileGBM"]
OTHERS = ["Ablation-level-target", "Extension-recalibration", "Extension-rival-game-layer", "Extension-rival-game-layer-alone"]
RNG = np.random.default_rng(20261114)


def holm(p: dict) -> dict:
    order = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, m in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * p[m]))
        out[m] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", action="append", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    R = pd.concat([pd.read_csv(p) for p in a.pairs], ignore_index=True)
    methods = [m for m in RIVALS + OTHERS + [PROPOSED, "Hindsight"] if m in R]
    per = R.groupby("letting_id")[methods].mean()
    summ = {"tag": a.tag, "sources": a.pairs, "pairs": int(len(R)), "lettings": int(R["letting_id"].nunique()),
            "mean_pctEE": {m: float(100 * R[m].mean()) for m in methods}, "tests": {},
            "median_markup": {m: float(R[m + "__mk"].median()) for m in methods if m + "__mk" in R},
            "win_rate": {m: float((R[m] > 0).mean()) for m in methods}}
    wts = R.groupby("letting_id").size().reindex(per.index).to_numpy(float)

    def wmean(d, w, axis=-1):
        return (d * w).sum(axis=axis) / w.sum(axis=axis)
    for group in (RIVALS, OTHERS):
        ps, pw, info = {}, {}, {}
        for m in group:
            if m not in per:
                continue
            d = (per[PROPOSED] - per[m]).to_numpy()
            # paired letting-cluster bootstrap of the difference in pair-weighted mean profit
            idx = RNG.integers(0, len(d), (10000, len(d)))
            bd = (d[idx] * wts[idx]).sum(1) / wts[idx].sum(1)
            p_two = float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())))
            p_two = max(p_two, 1.0 / 10000)
            res = bootstrap((d, wts), wmean, paired=True, vectorized=True, n_resamples=10000, method="BCa",
                            random_state=np.random.default_rng(7))
            try:
                pw[m] = float(wilcoxon(d, alternative="greater").pvalue)
            except ValueError:
                pw[m] = 1.0
            ps[m] = p_two
            info[m] = {"diff_pctEE": float(100 * wmean(d, wts)), "ci95_pctEE": [float(100 * res.confidence_interval.low), float(100 * res.confidence_interval.high)],
                       "rel_gain_pairs": float(R[PROPOSED].mean() / R[m].mean() - 1) if R[m].mean() > 0 else None, "p_raw": p_two,
                       "test": "two-sided paired letting bootstrap of the mean difference (BCa interval)", "wilcoxon_one_sided_p": pw[m]}
        for m, ph in holm(ps).items():
            info[m]["p_holm"] = ph
        for m, ph in holm(pw).items():
            info[m]["wilcoxon_p_holm"] = ph
        summ["tests"].update(info)
    bcols = [m for m in methods if m + "__brier" in R]
    summ["brier"] = {m: float(R[m + "__brier"].mean()) for m in bcols}
    perb = R.groupby("letting_id")[[m + "__brier" for m in bcols]].mean()
    summ["brier_tests"] = {}
    for group in (RIVALS, OTHERS):
        ps = {}
        for m in group:
            if m in bcols and m != PROPOSED:
                d = perb[m + "__brier"] - perb[PROPOSED + "__brier"]
                try:
                    ps[m] = float(wilcoxon(d, alternative="greater").pvalue)
                except ValueError:
                    ps[m] = 1.0
        for m, ph in holm(ps).items():
            summ["brier_tests"][m] = {"diff": float(summ["brier"][m] - summ["brier"][PROPOSED]),
                                      "rel_diff": float(summ["brier"][m] / summ["brier"][PROPOSED] - 1), "p_holm": ph}
    out = Path(a.out_dir) / f"i1b_{a.tag}_summary.json"
    out.write_text(json.dumps(summ, indent=1))
    for m in methods:
        t = summ["tests"].get(m, {})
        print(f"{m:34s} profit {summ['mean_pctEE'][m]:7.3f}  brier {summ['brier'].get(m, float('nan')):.5f}  "
              f"gain {100 * (t.get('rel_gain_pairs') or 0):6.1f}%  holm {t.get('p_holm', float('nan')):.4f}")


if __name__ == "__main__":
    main()
