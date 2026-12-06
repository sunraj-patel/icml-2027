"""Controlled contamination (docs/04_detector_prereg_v2.md section 2). Each function returns (task2, tr2, te2) with the injected leakage applied;
`level` is the fraction of test rows affected. Copies are appended to the task, so indices of the original rows are unchanged."""
import copy, numpy as np, pandas as pd
from .data import Task

def _append(task, idx, X_new, y_new=None, groups_override=None):
    t = copy.copy(task); idx = np.asarray(idx)
    t.X = pd.concat([task.X, X_new], ignore_index=True); t.y = np.concatenate([task.y, task.y[idx] if y_new is None else y_new])
    t.groups = {k: np.concatenate([v, (groups_override or {}).get(k, v[idx])]) for k, v in task.groups.items()}
    t.year = None if task.year is None else np.concatenate([task.year, task.year[idx]])
    t.inst_entities = None if task.inst_entities is None else list(task.inst_entities) + [task.inst_entities[i] for i in idx]
    return t, np.arange(len(task.y), len(t.y))

def _pick(te, level, rng): return rng.choice(te, max(1, int(round(level * len(te)))), replace=False)
def _numcols(X): return [c for c in X.columns if X[c].dtype != object]

def exact(task, tr, te, level, rng):
    idx = _pick(te, level, rng); t, new = _append(task, idx, task.X.iloc[idx]); return t, np.concatenate([tr, new]), te
def converted(task, tr, te, level, rng):
    idx = _pick(te, level, rng); Xn = task.X.iloc[idx].copy()
    for c in _numcols(Xn):
        v = Xn[c].astype(float); mag = 10 ** np.floor(np.log10(np.abs(v).where(v != 0, 1)))
        Xn[c] = np.round(v / mag, 1) * mag * 1.0001          # 2 significant digits and a tiny unit-scale change
    t, new = _append(task, idx, Xn); return t, np.concatenate([tr, new]), te
def perturbed(task, tr, te, level, rng, fx=0.05, fy=0.02):
    idx = _pick(te, level, rng); Xn = task.X.iloc[idx].copy()
    for c in _numcols(Xn): Xn[c] = Xn[c].astype(float) + rng.normal(0, fx * task.X[c].astype(float).std(), len(idx))
    t, new = _append(task, idx, Xn, task.y[idx] + rng.normal(0, fy * task.y.std(), len(idx))); return t, np.concatenate([tr, new]), te
def same_source(task, tr, te, level, rng):
    """move rows of test publications into training (different rows, same source)."""
    idx = _pick(te, level, rng); return task, np.concatenate([tr, idx]), np.setdiff1d(te, idx)
def cross_source(task, tr, te, level, rng, fx=0.5):
    """value recurrence: same material and target value, strongly different process features, reported under another source."""
    idx = _pick(te, level, rng); Xn = task.X.iloc[idx].copy()
    for c in _numcols(Xn): Xn[c] = Xn[c].astype(float) + rng.normal(0, fx * task.X[c].astype(float).std(), len(idx))
    other = rng.choice(tr, len(idx)); go = {k: v[other] for k, v in task.groups.items() if k != 'material'}
    t, new = _append(task, idx, Xn, groups_override=go); return t, np.concatenate([tr, new]), te
def temporal_reversal(task, tr, te, level, rng):
    k = max(1, int(round(level * len(te)))); late_tr = tr[np.argsort(-task.year[tr])[:k]]; early_te = te[np.argsort(task.year[te])[:k]]
    return task, np.concatenate([np.setdiff1d(tr, late_tr), early_te]), np.concatenate([np.setdiff1d(te, early_te), late_tr])
def target_derived(task, tr, te, level, rng, noise=0.5):
    """a feature equal to the target plus noise (noise in target SDs) present for a fraction `level` of all rows."""
    t = copy.copy(task); X = task.X.copy(); f = task.y + rng.normal(0, noise * task.y.std(), len(task.y)); mask = rng.random(len(f)) < level
    X['leak_feature'] = np.where(mask, f, np.nan); t.X = X; return t, tr, te

KINDS = dict(exact=exact, converted=converted, perturbed=perturbed, same_source=same_source, cross_source=cross_source,
             temporal_reversal=temporal_reversal, target_derived=target_derived)
def contaminate(task, tr, te, kind, level, seed):
    if level == 0: return task, tr, te
    return KINDS[kind](task, tr, te, level, np.random.default_rng(seed))
