"""Shared statistics: pooled out-of-fold metrics, DOI-cluster bootstrap, Kendall tau, noise floor."""
import numpy as np, itertools
from scipy.stats import kendalltau

def metrics(y, p): e = y - p; return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), r2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))

def cluster_boot_idx(clusters, B, rng):
    """B resamples of clusters (with replacement); returns list of row-index arrays."""
    u, inv = np.unique(clusters, return_inverse=True); rows = [np.where(inv == k)[0] for k in range(len(u))]; out = []
    for _ in range(B): pick = rng.integers(0, len(u), len(u)); out.append(np.concatenate([rows[k] for k in pick]))
    return out

def boot_stat(fn, clusters, B=2000, seed=0):
    """fn(row_index_array) -> float, computed on cluster resamples; returns (point, lo, hi)."""
    rng = np.random.default_rng(seed); pt = fn(np.arange(len(clusters))); bs = np.array([fn(ix) for ix in cluster_boot_idx(clusters, B, rng)])
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def kendall(a, b): return float(kendalltau(a, b)[0]) if len(a) > 2 else float('nan')
def halves(n): 
    s = list(range(n)); return [(list(c), [x for x in s if x not in c]) for c in itertools.combinations(s, n // 2) if 0 in c] if n % 2 == 0 else [(list(c), [x for x in s if x not in c]) for c in itertools.combinations(s, n // 2)]
