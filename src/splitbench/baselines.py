"""Baseline detectors (docs/04 section 5). Scores: higher = more suspicious."""
import time, numpy as np
from sklearn.neighbors import NearestNeighbors
from .detect import _matrix, _fit
from .splits import assign_groups

def run_baselines(task, tr, te, seed=0):
    out = {}; A = _matrix(task, tr, te); y = task.y
    def timed(n, f): t0 = time.time(); out[n] = (float(f()), time.time() - t0)
    dk = task.dupkey(); timed('B_exact', lambda: np.isin(dk[te], np.unique(dk[tr])).mean())
    timed('B_date', lambda: 0.0 if task.year is None else (task.year[te] < task.year[tr].max()).mean())
    def corrchg():
        best = 0.0
        for c in [c for c in task.X.columns if task.X[c].dtype != object]:
            v = task.X[c].astype(float).values; a, b = v[tr], v[te]; ma, mb = ~np.isnan(a), ~np.isnan(b)
            if ma.sum() > 20 and mb.sum() > 20 and np.nanstd(a) > 0 and np.nanstd(b) > 0: best = max(best, abs(np.corrcoef(a[ma], y[tr][ma])[0, 1] - np.corrcoef(b[mb], y[te][mb])[0, 1]))
        return best
    timed('B_corrchange', corrchg)
    def knn():
        nn = NearestNeighbors(n_neighbors=2).fit(A[0]); din = np.median(nn.kneighbors(A[0])[0][:, 1]); dte = np.median(nn.kneighbors(A[1], n_neighbors=1)[0][:, 0]); return 1 - dte / (din + 1e-12)
    timed('B_knn', knn)
    def gapheur():
        m = _fit(task, tr, A, seed); rt = np.sqrt(np.mean((y[te] - m.predict(A[1])) ** 2))
        fold = assign_groups(task.groups['doi'][tr], 3, np.random.default_rng(seed)); errs = []
        for k in range(3):
            a_, b_ = fold != k, fold == k
            if a_.sum() < 10 or b_.sum() < 10: continue
            mk = _fit(task, tr[a_], (A[0][a_], None), seed); errs.append(np.mean((y[tr][b_] - mk.predict(A[0][b_])) ** 2))
        rg = np.sqrt(np.mean(errs)) if errs else rt; return (rg - rt) / (rg + 1e-12)
    timed('B_gap', gapheur)
    def perf():
        m = _fit(task, tr, A, seed); p = m.predict(A[1]); return 1 - np.sum((y[te] - p) ** 2) / np.sum((y[te] - y[te].mean()) ** 2)
    timed('B_perf', perf)
    def corr():
        best = 0.0
        for c in [c for c in task.X.columns if task.X[c].dtype != object]:
            v = task.X[c].astype(float).values[tr]; m = ~np.isnan(v)
            if m.sum() > 20 and np.nanstd(v) > 0: best = max(best, abs(np.corrcoef(v[m], y[tr][m])[0, 1]))
        return best
    timed('B_corr', corr)
    return out
