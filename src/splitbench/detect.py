"""Leakage detectors (docs/04_detector_prereg_v2.md). D* read data + partition; M* read a fitted model's behaviour on the partition.
Every detector returns a float score (higher = more evidence of leakage); severity is assigned from calibration quantiles in detect_eval."""
import numpy as np, pandas as pd, time
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import balanced_accuracy_score, r2_score
from .models import _pre
import lightgbm as lgb

def _matrix(task, tr, te):
    pre = _pre(task.X.iloc[tr], True).fit(task.X.iloc[tr]); return pre.transform(task.X.iloc[tr]), pre.transform(task.X.iloc[te])

def d1_duplicates(task, tr, te, A=None):
    A = A or _matrix(task, tr, te); Atr, Ate = A
    dk = task.dupkey(); exact = float(np.isin(dk[te], np.unique(dk[tr])).mean())
    nn = NearestNeighbors(n_neighbors=2).fit(Atr); d_in = nn.kneighbors(Atr)[0][:, 1]; thr = np.quantile(d_in[d_in > 0], 0.01) if (d_in > 0).any() else 0.0
    d_te = nn.kneighbors(Ate, n_neighbors=1)[0][:, 0]; near = float((d_te <= max(thr, 1e-9)).mean())
    return max(exact, near)

def d2_overlap(task, tr, te, nperm=30, seed=0):
    """per-channel share of test rows whose provenance label also occurs in training (+ z-score against a label-permutation null, descriptive).
    Returns {channel: share}. Severity is assigned per channel from clean calibration partitions, not from the permutation null."""
    rng = np.random.default_rng(seed); out = {}
    for k, lab in task.groups.items(): out[k] = float(np.isin(lab[te], np.unique(lab[tr])).mean())
    return out

def d3_temporal(task, tr, te):
    if task.year is None: return 0.0
    return float((task.year[te] < task.year[tr].max()).mean())

def d4_target_derived(task, tr, te, maxn=4000, seed=0):
    rng = np.random.default_rng(seed); idx = tr if len(tr) <= maxn else rng.choice(tr, maxn, replace=False); best = 0.0
    for c in [c for c in task.X.columns if task.X[c].dtype != object]:
        v = task.X[c].iloc[idx].astype(float); m = v.notna().values
        if m.sum() < 30 or v[m].nunique() < 3: continue
        pred = cross_val_predict(DecisionTreeRegressor(max_depth=4, min_samples_leaf=10), v[m].values.reshape(-1, 1), task.y[idx][m], cv=3)
        best = max(best, float(r2_score(task.y[idx][m], pred)))
    return best

def d5_inst_overlap(task, tr, te):
    if task.inst_entities is None: return 0.0
    tr_ent = set(e for i in tr for e in task.inst_entities[i]); return float(np.mean([any(e in tr_ent for e in task.inst_entities[i]) for i in te]))

def _fit(task, tr, A, seed=0, y=None):
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=2)
    return m.fit(A[0], task.y[tr] if y is None else y)

def m1_recall(task, tr, te, model, A):
    Atr, Ate = A; nn = NearestNeighbors(n_neighbors=1).fit(Atr); j = nn.kneighbors(Ate)[1][:, 0]; yt = task.y[te]
    rm = lambda p: float(np.sqrt(np.mean((yt - p) ** 2))); base = rm(np.full(len(te), task.y[tr].mean()))
    return max(0.0, 1 - rm(task.y[tr][j]) / base)          # skill of pure lookup relative to the training mean

def m2_relation_gap(task, tr, te, model, A, nperm=100, seed=0):
    rng = np.random.default_rng(seed); err = (task.y[te] - model.predict(A[1])) ** 2
    rel = np.zeros(len(te), bool)
    for k in ('curve', 'doi', 'material'):
        if k in task.groups: rel |= np.isin(task.groups[k][te], np.unique(task.groups[k][tr]))
    if task.inst_entities is not None:
        tr_ent = set(e for i in tr for e in task.inst_entities[i]); rel |= np.array([any(e in tr_ent for e in task.inst_entities[i]) for i in te])
    if rel.sum() < 10 or (~rel).sum() < 10: return 0.0
    gap = lambda r: (np.sqrt(err[~r].mean()) - np.sqrt(err[r].mean())) / np.sqrt(err.mean())
    obs = gap(rel); null = np.array([gap(rng.permutation(rel)) for _ in range(nperm)]); return float(max(0.0, (obs - null.mean()) / (null.std() + 1e-9)))

def m3_probe(task, tr, te, model, A, topk=20, seed=0):
    lab = task.groups.get('doi')[te]; u, c = np.unique(lab, return_counts=True); top = set(u[np.argsort(-c)[:topk]]); y = np.where(np.isin(lab, list(top)), lab, 'other')
    if len(np.unique(y)) < 3 or len(te) < 60: return 0.0
    def feats(mod, Ate): return np.column_stack([mod.predict(Ate), mod.predict(Ate, pred_leaf=True)[:, :20], Ate[:, :min(10, Ate.shape[1])]])
    def acc(mod, yy):
        F = feats(mod, A[1]); cv = min(3, np.bincount(pd.factorize(yy)[0]).min()); 
        if cv < 2: return 0.0
        p = cross_val_predict(lgb.LGBMClassifier(n_estimators=60, learning_rate=0.1, num_leaves=15, min_child_samples=3, random_state=seed, verbose=-1, n_jobs=1), F, yy, cv=cv); return balanced_accuracy_score(yy, p)
    real = acc(model, y); shuf = acc(_fit(task, tr, A, seed, y=np.random.default_rng(seed).permutation(task.y[tr])), y)
    return float(max(0.0, real - shuf))

DETECTORS = ['D1', 'D2', 'D3', 'D4', 'D5', 'M1', 'M2', 'M3']
def run_all(task, tr, te, seed=0, which=DETECTORS):
    """returns {detector: (score, seconds)}"""
    out = {}; A = _matrix(task, tr, te); model = None
    def timed(name, f):
        t0 = time.time(); out[name] = (float(f()), time.time() - t0)
    if 'D1' in which: timed('D1', lambda: d1_duplicates(task, tr, te, A))
    if 'D2' in which:
        t0 = time.time(); sh = d2_overlap(task, tr, te, seed=seed); dt = time.time() - t0
        for k, v in sh.items(): out[f'D2:{k}'] = (float(v), dt / len(sh))
    if 'D3' in which: timed('D3', lambda: d3_temporal(task, tr, te))
    if 'D4' in which: timed('D4', lambda: d4_target_derived(task, tr, te, seed=seed))
    if 'D5' in which: timed('D5', lambda: d5_inst_overlap(task, tr, te))
    if any(w.startswith('M') for w in which):
        model = _fit(task, tr, A, seed)
        if 'M1' in which: timed('M1', lambda: m1_recall(task, tr, te, model, A))
        if 'M2' in which: timed('M2', lambda: m2_relation_gap(task, tr, te, model, A, seed=seed))
        if 'M3' in which: timed('M3', lambda: m3_probe(task, tr, te, model, A, seed=seed))
    return out
