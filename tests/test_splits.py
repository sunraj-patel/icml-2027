import numpy as np, pytest
from splitbench.data import Task
import pandas as pd
from splitbench.splits import outer_splits, inner_splits, overlap, assign_groups, available

def toy(n=600, ng=40, seed=0):
    r = np.random.default_rng(seed); g = r.integers(0, ng, n).astype(str); yr = (2010 + r.integers(0, 12, ng))[g.astype(int)].astype(float)
    X = pd.DataFrame(dict(a=r.normal(size=n), b=r.normal(size=n)))
    return Task('toy', X, r.normal(size=n), groups=dict(doi=g, material=(g.astype(int) % 7).astype(str)), year=yr)

@pytest.mark.parametrize('p', ['group_doi', 'group_material'])
def test_group_splits_share_no_group(p):
    t = toy(); key = t.groups['doi' if p == 'group_doi' else 'material']
    for seed in range(5):
        for tr, te, _ in outer_splits(t, p, seed):
            assert not set(key[tr]) & set(key[te]); assert len(np.intersect1d(tr, te)) == 0
def test_every_row_tested_once_per_seed():
    t = toy()
    for p in ['random', 'group_doi']:
        te = np.concatenate([x[1] for x in outer_splits(t, p, 3)]); assert sorted(te) == list(range(len(t.y)))
def test_temporal_is_forward_only_and_paper_disjoint():
    t = toy()
    for tr, te, m in outer_splits(t, 'temporal', 0):
        assert t.year[tr].max() <= m['cutoff_year'] < t.year[te].min() and not set(t.groups['doi'][tr]) & set(t.groups['doi'][te])
def test_inner_splits_stay_inside_train_and_respect_groups():
    t = toy()
    for tr, te, _ in outer_splits(t, 'group_doi', 1):
        for itr, va in inner_splits(t, tr, 'group_doi', 1):
            assert set(itr) | set(va) <= set(tr) and not set(t.groups['doi'][itr]) & set(t.groups['doi'][va]); assert not set(va) & set(te)
def test_seed_determinism_and_variation():
    t = toy(); a = outer_splits(t, 'group_doi', 7)[0][1]; b = outer_splits(t, 'group_doi', 7)[0][1]; c = outer_splits(t, 'group_doi', 8)[0][1]
    assert (a == b).all() and not (len(a) == len(c) and (a == c).all())
def test_overlap_reports_zero_for_grouped_and_high_for_random():
    t = toy(); tr, te, _ = outer_splits(t, 'group_doi', 0)[0]; assert overlap(t, tr, te)['share_doi_in_train'] == 0
    tr, te, _ = outer_splits(t, 'random', 0)[0]; assert overlap(t, tr, te)['share_doi_in_train'] > 0.9
def test_preprocessing_uses_train_only():
    from splitbench.models import _pre
    X = pd.DataFrame(dict(a=[1., 2, 3, 1000]), dtype=float); pre = _pre(X.iloc[:3], True).fit(X.iloc[:3])
    assert pre.named_transformers_['num'].named_steps['sc'].mean_[0] == pytest.approx(2.0)   # test row (1000) not in the fit
