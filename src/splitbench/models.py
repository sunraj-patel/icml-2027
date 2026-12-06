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

MODELS = ['ridge', 'rf', 'xgb', 'lgbm', 'catboost', 'mlp']

class TorchMLP:
    """Amendment 1 (docs/prereg_amendments.md): replaces sklearn MLPRegressor for speed. Same grid semantics: hidden sizes, weight decay (alpha),
    Adam lr. Standardised target, batch 512, 200 epochs, MSE loss; GPU if available. sklearn-compatible fit/predict."""
    def __init__(self, hidden_layer_sizes=(64, 64), alpha=1e-4, learning_rate_init=1e-3, epochs=200, batch=512, random_state=0):
        self.hidden_layer_sizes, self.alpha, self.learning_rate_init, self.epochs, self.batch, self.random_state = hidden_layer_sizes, alpha, learning_rate_init, epochs, batch, random_state
    def get_params(self, deep=False): return dict(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha, learning_rate_init=self.learning_rate_init, epochs=self.epochs, batch=self.batch, random_state=self.random_state)
    def set_params(self, **k): [setattr(self, a, b) for a, b in k.items()]; return self
    def fit(self, X, y):
        import torch; torch.manual_seed(self.random_state); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; self.dev = dev
        X = torch.tensor(np.asarray(X, np.float32), device=dev); y = torch.tensor(np.asarray(y, np.float32).reshape(-1, 1), device=dev)
        self.ym, self.ys = float(y.mean()), float(y.std() + 1e-8); y = (y - self.ym) / self.ys
        layers, d = [], X.shape[1]
        for h in self.hidden_layer_sizes: layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]; d = h
        self.net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1)).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate_init, weight_decay=self.alpha); g = torch.Generator(device='cpu').manual_seed(self.random_state)
        n = len(X)
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g).to(dev)
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]; opt.zero_grad(); torch.nn.functional.mse_loss(self.net(X[b]), y[b]).backward(); opt.step()
        return self
    def predict(self, X):
        import torch
        with torch.no_grad(): return (self.net(torch.tensor(np.asarray(X, np.float32), device=self.dev)).cpu().numpy().ravel() * self.ys + self.ym)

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
    if m == 'mlp': return TorchMLP(**p, random_state=seed)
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
