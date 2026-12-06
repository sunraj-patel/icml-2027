"""H3 synthetic control: features and target with a group random effect and group-level covariate shift but NO record-level recurrence
(rows are independent given their group). Group sizes copy a real task's DOI size distribution."""
import numpy as np, pandas as pd
from .data import Task

def synthetic_task(group_counts, f, s, seed, d=8):
    """f: share of target variance due to the group random effect; s: SD of group-level mean shift in each feature (in feature SDs)."""
    rng = np.random.default_rng(seed); G = len(group_counts); gid = np.repeat(np.arange(G), group_counts); n = len(gid)
    mu = rng.normal(0, s, (G, d)); X = rng.normal(size=(n, d)) + mu[gid]
    beta = rng.normal(size=d); signal = X @ beta; sig_var = signal.var()
    # variance budget: total = signal + group effect + noise; group effect share f, noise share 0.2 of total
    tot = sig_var / max(1e-9, 1 - f - 0.2); u = rng.normal(0, np.sqrt(f * tot), G)[gid]; eps = rng.normal(0, np.sqrt(0.2 * tot), n)
    y = signal + u + eps
    return Task(f'synth_f{f}_s{s}', pd.DataFrame(X, columns=[f'x{i}' for i in range(d)]), y, groups=dict(doi=np.array([f'g{g}' for g in gid])), year=None)
