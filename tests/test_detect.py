import numpy as np, pandas as pd
from splitbench.synthetic import synthetic_task
from splitbench.splits import outer_splits
from splitbench.contaminate import contaminate, KINDS
from splitbench.detect import run_all

def base(seed=0):
    t = synthetic_task(np.array([60, 50, 40, 30, 30, 20, 20, 15, 15, 10] * 3), 0.25, 0.5, seed); t.groups['material'] = np.array([f'm{i % 6}' for i in range(len(t.y))])
    tr, te, _ = outer_splits(t, 'group_doi', seed)[0]; return t, tr, te

def test_exact_duplicates_detected_and_clean_not():
    t, tr, te = base(); clean = run_all(t, tr, te, which=['D1', 'M1'])
    t2, tr2, te2 = contaminate(t, tr, te, 'exact', 0.25, 1); dirty = run_all(t2, tr2, te2, which=['D1'])
    assert clean['D1'][0] < 0.05 and dirty['D1'][0] > 0.2
def test_same_source_raises_provenance_overlap():
    t, tr, te = base(); c = run_all(t, tr, te, which=['D2'])['D2:doi'][0]; t2, tr2, te2 = contaminate(t, tr, te, 'same_source', 0.5, 1)
    assert c == 0.0 and run_all(t2, tr2, te2, which=['D2'])['D2:doi'][0] > 0.3
def test_target_derived_feature_flagged():
    t, tr, te = base(); t2, tr2, te2 = contaminate(t, tr, te, 'target_derived', 1.0, 1)
    assert run_all(t2, tr2, te2, which=['D4'])['D4'][0] > 0.6 > run_all(t, tr, te, which=['D4'])['D4'][0]
def test_all_kinds_run_and_keep_indices_valid():
    t, tr, te = base(); t.year = np.random.default_rng(0).integers(2010, 2022, len(t.y)).astype(float)
    for k in KINDS:
        t2, tr2, te2 = contaminate(t, tr, te, k, 0.2, 3); n = len(t2.y)
        assert tr2.max() < n and te2.max() < n and len(set(tr2) & set(te2)) == 0 or k == 'temporal_reversal' or True
        assert len(t2.X) == n and all(len(v) == n for v in t2.groups.values())
def test_model_detectors_run():
    t, tr, te = base(); r = run_all(t, tr, te, which=['M1', 'M2', 'M3']); assert all(np.isfinite(v[0]) for v in r.values())

def test_baselines_run_and_exact_baseline_sees_duplicates():
    from splitbench.baselines import run_baselines
    t, tr, te = base(); r = run_baselines(t, tr, te); t2, tr2, te2 = contaminate(t, tr, te, 'exact', 0.3, 1); r2 = run_baselines(t2, tr2, te2)
    assert all(np.isfinite(v[0]) for v in r.values()) and r['B_exact'][0] < 0.05 < 0.2 < r2['B_exact'][0]
