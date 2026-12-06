import numpy as np, pandas as pd
from splitbench.data import Task
from splitbench.counterfactual import draw_design, build_train
from splitbench.synthetic import synthetic_task

def toy(n=1500, ng=60, seed=0):
    r = np.random.default_rng(seed); g = r.integers(0, ng, n); cur = (g * 10 + r.integers(0, 3, n)).astype(str); comm = (g % 60)
    return Task('toy', pd.DataFrame(dict(a=r.normal(size=n), b=r.normal(size=n))), r.normal(size=n),
                groups=dict(doi=g.astype(str), curve=cur), inst_entities=[(f'e{x}', f'e{(x*7)%50}') for x in comm])

def test_design_properties():
    t = toy()
    for seed in range(5):
        d = draw_design(t, seed); T = d['T']; doi = t.groups['doi']; rng = np.random.default_rng(1)
        assert set(doi[T]) <= set(d['test_dois'])
        assert not set(doi[d['strict']]) & set(d['test_dois'])
        E = set(e for i in np.where(np.isin(doi, d['test_dois']))[0] for e in t.inst_entities[i]); assert not any(set(t.inst_entities[i]) & E for i in d['strict'])   # strict shares no institution entity with test DOIs
        for name in list(d['cond']) + ['C0ctrl']:
            tr = build_train(d, name, rng); assert len(tr) == d['n'] and len(np.unique(tr)) == len(tr) and not np.intersect1d(tr, T).size
        assert set(doi[d['cond']['C2']]) <= set(d['test_dois'])          # same-DOI relatives share a test DOI
        assert set(t.groups['curve'][d['cond']['C2a']]) <= set(t.groups['curve'][T]) and not set(t.groups['curve'][d['cond']['C2b']]) & set(t.groups['curve'][T])
        assert not set(doi[d['cond']['C1']]) & set(d['test_dois']) and all(set(t.inst_entities[i]) & E for i in d['cond']['C1'])
        assert len(d['cond']['C3']) == len(d['cond']['C1']) + len(d['cond']['C2'])
def test_synthetic_has_group_structure_and_no_duplicates():
    cnt = np.array([50, 30, 20, 10, 5, 5]); t0 = synthetic_task(cnt, 0.0, 0.0, 1); t1 = synthetic_task(cnt, 0.5, 1.0, 1)
    assert len(t0.y) == cnt.sum() and len(set(t0.dupkey())) == len(t0.y)
    g = t1.groups['doi']; between = np.var([t1.y[g == k].mean() for k in np.unique(g)]); w0 = np.var([t0.y[t0.groups['doi'] == k].mean() for k in np.unique(t0.groups['doi'])])
    assert between > w0
