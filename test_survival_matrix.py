import importlib.util, sys
from pathlib import Path
import numpy as np
spec = importlib.util.spec_from_file_location("fw", Path(__file__).resolve().parents[1] / "scripts" / "13_framework_v2.py")
fw = importlib.util.module_from_spec(spec); spec.loader.exec_module(fw)

def ref(Q, G):
    G = np.broadcast_to(G, (Q.shape[0], G.shape[-1])) if G.ndim == 1 else G
    return np.array([1 - np.interp(G[i], Q[i], fw.TAUS, left=0.0, right=1.0) for i in range(Q.shape[0])])

def test_shared_grid():
    rng = np.random.default_rng(0)
    Q = np.sort(rng.normal(0, 0.1, (200, len(fw.TAUS))), axis=1)
    G = np.linspace(-0.4, 0.4, 301)
    assert np.allclose(fw.survival_matrix(Q, G), ref(Q, G), atol=1e-12)

def test_row_grid_and_ties():
    rng = np.random.default_rng(1)
    Q = np.sort(np.round(rng.normal(0, 0.1, (150, len(fw.TAUS))), 2), axis=1)   # rounding creates tied knots
    G = rng.normal(0, 0.15, (150, 77))
    assert np.allclose(fw.survival_matrix(Q, G), ref(Q, G), atol=1e-12)
