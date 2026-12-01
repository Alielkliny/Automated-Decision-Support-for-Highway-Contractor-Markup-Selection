import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fw", ROOT / "scripts" / "13_framework_v2.py")
fw = importlib.util.module_from_spec(spec); spec.loader.exec_module(fw)


def test_batch_matches_per_letting():
    L, P, B = fw.prep(ROOT / "data" / "processed")
    pb = pd.read_parquet(ROOT / "data/processed/i1_pool_pb.parquet", columns=["letting_id", "firm"] + fw.PB_FIRM)
    lpb = pd.read_parquet(ROOT / "data/processed/i1_lettings_pb.parquet", columns=["letting_id"] + fw.PB_LET)
    P = P.merge(pb, on=["letting_id", "firm"], how="left").merge(lpb, on="letting_id", how="left"); P.index = range(len(P))
    L = L.merge(lpb, on="letting_id", how="left")
    B = B.merge(pb, on=["letting_id", "firm"], how="left").merge(lpb, on="letting_id", how="left")
    tr = L[(L["date"] >= "2019-01-01") & (L["date"] <= "2019-12-31")]["letting_id"]
    S = fw.Structural().fit(P[P["letting_id"].isin(tr)], L[L["letting_id"].isin(tr)], B[B["letting_id"].isin(tr)])
    ev = list(L[(L["date"] >= "2020-03-01") & (L["date"] <= "2020-03-31") & (L["n_bidders"] >= 2)]["letting_id"][:15])
    new = fw.structural_rows(S, L, P, B, ev)
    Lix = L.set_index("letting_id")
    old = []
    for lid in ev:
        Pl = P[P["letting_id"] == lid]
        Bl = B[B["letting_id"] == lid]
        if len(Pl) == 0 or len(Bl) < 2:
            continue
        T = S.letting(Pl, Lix.loc[lid], S.q_of(Pl, L))
        for idx, b in Bl.iterrows():
            f, _ = S.features(T, b["firm"], float(np.log(b["ratio"])))
            f["row"] = idx
            old.append(f)
    old = pd.DataFrame(old).set_index("row").loc[new.index]
    assert len(new) > 20
    assert np.allclose(new[fw.SFEATS].to_numpy(float), old[fw.SFEATS].to_numpy(float), atol=1e-9)
