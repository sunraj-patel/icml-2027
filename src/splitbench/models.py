"""Models with train-only preprocessing and a fixed random-search tuning budget evaluated on protocol-matched inner folds."""
import time, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor

MODELS = ['ridge', 'rf', 'xgb', 'lgbm', 'catboost', 'mlp']
def _space(m):
    return {'ridge': [dict(alpha=a) for a in (0.01, 0.1, 1, 10, 100, 1000)],
            'rf': [dict(min_samples_leaf=l, max_features=f) for l in (1, 3, 8) for f in (0.33, 0.7, 1.0)],
            'xgb': [dict(max_depth=d, learning_rate=lr, min_child_weight=w) for d in (3, 6, 9) for lr in (0.05, 0.15) for w in (1, 5)],
            'lgbm': [dict(num_leaves=l, learning_rate=lr, min_child_samples=c) for l in (15, 63) for lr in (0.05, 0.15) for c in (5, 20)],
            'catboost': [dict(depth=d, learning_rate=lr, l2_leaf_reg=l2) for d in (4, 6, 8) for lr in (0.05, 0.15) for l2 in (1, 10)],
            'mlp': [dict(hidden_layer_sizes=h, alpha=a, learning_rate_init=lr) for h in ((64, 64), (128, 128)) for a in (1e-4, 1e-2) for lr in (1e-3, 3e-3)]}[m]
def _make(m, p, seed, nthreads):
    if m == 'ridge': return Ridge(**p, random_state=seed)
    if m == 'rf': return RandomForestRegressor(n_estimators=200, **p, n_jobs=nthreads, random_state=seed)
    if m == 'xgb': return xgb.XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.8, **p, n_jobs=nthreads, random_state=seed, verbosity=0)
    if m == 'catboost': return CatBoostRegressor(iterations=400, **p, thread_count=nthreads, random_seed=seed, verbose=0, allow_writing_files=False)
    if m == 'mlp': return TransformedTargetRegressor(MLPRegressor(max_iter=300, early_stopping=False, **p, random_state=seed), transformer=StandardScaler())
    return lgb.LGBMRegressor(n_estimators=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, **p, n_jobs=nthreads, random_state=seed, verbose=-1)
def _pre(X, scale):
    cat = [c for c in X.columns if X[c].dtype == object]; num = [c for c in X.columns if c not in cat]
    nt = [('imp', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=False))] + ([('sc', StandardScaler())] if scale else [])
    return ColumnTransformer([('num', Pipeline(nt), num), ('cat', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='__na__')),
            ('oh', OneHotEncoder(handle_unknown='ignore', min_frequency=5, sparse_output=False))]), cat)])   # fitted on training rows only
def fit_predict(m, p, X, y, tr, te, seed, nthreads):
    pipe = Pipeline([('pre', _pre(X.iloc[tr], m in ('ridge', 'mlp'))), ('m', _make(m, p, seed, nthreads))]); pipe.fit(X.iloc[tr], y[tr]); return pipe.predict(X.iloc[te])
def rmse(a, b): return float(np.sqrt(mean_squared_error(a, b)))
def tune_and_eval(m, task, tr, te, inner, seed, budget=6, nthreads=4):
    t0 = time.time(); rng = np.random.default_rng(seed); sp = _space(m); idx = rng.permutation(len(sp))[:budget]
    best, bs = None, np.inf
    for i in idx:
        s = np.mean([rmse(task.y[va], fit_predict(m, sp[i], task.X, task.y, itr, va, seed, nthreads)) for itr, va in inner])
        if s < bs: best, bs = sp[i], s
    t_tune = time.time() - t0; t1 = time.time()
    pred = fit_predict(m, best, task.X, task.y, tr, te, seed, nthreads); yt = task.y[te]
    base = np.full(len(te), task.y[tr].mean())
    return dict(model=m, params=best, inner_rmse=float(bs), r2=float(r2_score(yt, pred)), mae=float(mean_absolute_error(yt, pred)), rmse=rmse(yt, pred),
                mean_baseline_rmse=rmse(yt, base), t_tune_s=t_tune, t_fit_s=time.time() - t1)
