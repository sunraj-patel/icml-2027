"""H1 fixed-test-set counterfactual (design frozen in docs/03 sec. 3, clarified in docs/prereg_amendments.md Amendment 4).
Test DOIs -> test rows T (half of each test DOI) + same-DOI relatives. Strict pool = rows from DOIs (and institution communities) unrelated to T.
Conditions add relatives back at a matched training size, so conditions differ in composition, not size."""
import numpy as np
from .splits import inner_splits
from .models import tune_and_eval

def draw_design(task, seed, frac=None, min_dois=5):
    """Amendment 4 design. frac defaults to 0.05 of DOIs when institution entities exist (AM), else 0.10.
    With curve labels: within a test DOI, half of the curves are test curves (their rows split half T / half same-curve relatives) and the rest are
    other-curve relatives. Institution relatives = rows from other DOIs sharing any institution entity with a test DOI."""
    frac = frac if frac is not None else (0.05 if task.inst_entities is not None else 0.10)
    rng = np.random.default_rng(seed); doi = task.groups['doi']; udoi, cnt = np.unique(doi, return_counts=True)
    elig = udoi[cnt >= 2]; k = int(min(len(elig), max(min_dois, round(frac * len(udoi))))); test_dois = rng.choice(elig, k, replace=False)
    curve = task.groups.get('curve'); T, same_curve, other_curve = [], [], []
    for d in test_dois:
        idx = np.where(doi == d)[0]
        if curve is None:
            idx = rng.permutation(idx); h = max(1, len(idx) // 2); T += list(idx[:h]); same_curve += list(idx[h:]); continue
        cs = rng.permutation(np.unique(curve[idx])); nt = max(1, (len(cs) + 1) // 2); tc = set(cs[:nt])
        for c in cs[:nt]:
            r = rng.permutation(idx[curve[idx] == c]); h = max(1, len(r) // 2); T += list(r[:h]); same_curve += list(r[h:])
        for c in cs[nt:]: other_curve += list(idx[curve[idx] == c])
    T = np.array(sorted(T)); sc = np.array(sorted(same_curve), int); oc = np.array(sorted(other_curve), int); intest = np.isin(doi, test_dois)
    dk = task.dupkey(); dupT = np.isin(dk, np.unique(dk[T]))          # rows with the same feature vector as a test row are excluded everywhere
    if task.inst_entities is not None:
        E = set(e for i in T for e in task.inst_entities[i]) | set(e for d in test_dois for e in task.inst_entities[np.where(doi == d)[0][0]])
        incomm = np.array([(not intest[i]) and any(e in E for e in task.inst_entities[i]) for i in range(len(doi))])
    else: incomm = np.zeros(len(doi), bool)
    strict = np.where(~intest & ~incomm & ~dupT)[0]; inst_rel = np.where(~intest & incomm & ~dupT)[0]; sc, oc = sc[~dupT[sc]], oc[~dupT[oc]]
    rel = np.concatenate([sc, oc]); cond = {'C0': np.array([], int), 'C2': rel, 'C3': np.concatenate([rel, inst_rel])}
    if task.inst_entities is not None: cond['C1'] = inst_rel
    if curve is not None: cond['C2a'] = sc; cond['C2b'] = oc
    a_max = max(len(v) for v in cond.values()); n = len(strict) - a_max
    return dict(T=T, test_dois=test_dois, strict=strict, cond=cond, n=n, rng=rng)

def build_train(design, name, rng):
    """training rows: the added relatives plus random strict rows up to the common size n; name 'C0ctrl' = independent strict subsample."""
    add = design['cond'].get(name, np.array([], int)); n = design['n']
    return np.concatenate([add, rng.choice(design['strict'], n - len(add), replace=False)])

def run_seed(task, seed, models, budget=6, nthreads=4, min_n=100):
    d = draw_design(task, seed)
    if d['n'] < min_n: return [dict(seed=seed, skipped=True, reason='strict pool too small', n=int(d['n']))]
    out = []; T = d['T']; rng = np.random.default_rng(seed + 777)
    for name in list(d['cond']) + ['C0ctrl']:
        tr = build_train(d, name, rng); assert len(tr) == d['n'] and not np.intersect1d(tr, T).size
        inner = inner_splits(task, tr, 'group_doi', seed)
        for m in models:
            r = tune_and_eval(m, task, tr, T, inner, seed, budget, nthreads)
            r.update(condition=name, seed=seed, n_train=int(len(tr)), n_test=int(len(T)), n_added=int(len(d['cond'].get(name, []))), n_test_dois=int(len(d['test_dois'])), strict_pool=int(len(d['strict']))); out.append(r)
    return out
