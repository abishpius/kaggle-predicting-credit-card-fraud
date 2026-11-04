"""Round one: run on Kaggle GPU; four base models and one validated blend."""
import os
os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 20261103
START = time.time()
DATA = next(p.parent for p in Path('/kaggle/input').rglob('train.csv')
            if (p.parent / 'sample_submission.csv').exists())
OUT = Path('/kaggle/working')
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True, check=True).stdout.strip()
print('GPU:', gpu, flush=True)
train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')
sample = pd.read_csv(DATA / 'sample_submission.csv')
assert sample.columns.tolist() == ['id', 'is_fraud']
assert train.id.is_unique and test.id.is_unique
assert np.array_equal(test.id, sample.id)
assert set(train.is_fraud.unique()) == {0, 1}
assert not set(train.id).intersection(test.id)
y = train.is_fraud.to_numpy(dtype=np.int8)
X = train.drop(columns=['id', 'is_fraud'])
T = test.drop(columns='id')
assert X.columns.tolist() == T.columns.tolist()
cats = X.select_dtypes(include=['object', 'category']).columns.tolist()
nums = [c for c in X if c not in cats]
for c in cats:
    X[c] = X[c].fillna('__MISSING__').astype(str)
    T[c] = T[c].fillna('__MISSING__').astype(str)
for c in nums:
    X[c] = X[c].astype('float32').replace([np.inf, -np.inf], np.nan)
    T[c] = T[c].astype('float32').replace([np.inf, -np.inf], np.nan)
fingerprint = hashlib.sha256()
for name in ['train.csv', 'test.csv']:
    with (DATA / name).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            fingerprint.update(block)
fingerprint = fingerprint.hexdigest()
versions = {p: importlib.metadata.version(p) for p in
            ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'catboost']}
eda = {'train_shape': train.shape, 'test_shape': test.shape, 'positive_rate': float(y.mean()),
       'categorical_cardinality': {c: int(X[c].nunique()) for c in cats},
       'missing_train': X.isna().sum().to_dict(), 'missing_test': T.isna().sum().to_dict(),
       'duplicate_feature_rows': int(X.duplicated().sum()),
       'target_rate_by_id_decile': train.groupby(pd.qcut(train.id, 10), observed=True).is_fraud.mean().tolist(),
       'numeric_mean_train': X[nums].mean().to_dict(), 'numeric_mean_test': T[nums].mean().to_dict(),
       'unseen_test_categories': {c: int((~T[c].isin(X[c].unique())).sum()) for c in cats},
       'versions': versions, 'fingerprint': fingerprint}
print('EDA:', json.dumps(eda, default=str), flush=True)
(OUT / 'summary.json').write_text(json.dumps(eda, indent=2, default=str))
splits = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, y))
fold_id = np.full(len(X), -1, dtype=np.int8)
for f, (_, va) in enumerate(splits):
    fold_id[va] = f
predictions = {'train_id': train.id.to_numpy(), 'test_id': test.id.to_numpy(), 'fold': fold_id, 'target': y}
records = []

def persist():
    temp = OUT / 'predictions.tmp.npz'
    np.savez_compressed(temp, **predictions)
    temp.replace(OUT / 'predictions.npz')
    pd.DataFrame(records).to_csv(OUT / 'experiments.csv', index=False)

def save_submission(name, probability):
    assert probability.shape == (len(test),)
    assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
    output = sample.copy()
    output['is_fraud'] = probability
    path = OUT / f'submission_{name}.csv'
    output.to_csv(path, index=False, float_format='%.10f')
    loaded = pd.read_csv(path)
    assert loaded.columns.tolist() == sample.columns.tolist()
    assert np.array_equal(loaded.id, sample.id) and loaded.id.is_unique
    assert loaded.is_fraud.between(0, 1).all()

# Native categories use a feature-only vocabulary, shared for stable GPU codes.
Xtree, Ttree = X.copy(), T.copy()
for c in cats:
    dtype = pd.CategoricalDtype(sorted(set(X[c]).union(T[c])))
    Xtree[c] = Xtree[c].astype(dtype)
    Ttree[c] = Ttree[c].astype(dtype)

configs = {
    'linear': {'C': 0.5, 'max_iter': 400, 'solver': 'lbfgs', 'tol': 0.0001},
    'xgb_shallow': {'max_depth': 4, 'min_child_weight': 20, 'reg_lambda': 10.0},
    'xgb_deep': {'max_depth': 7, 'min_child_weight': 20, 'reg_lambda': 10.0},
    'catboost': {'iterations': 2000, 'depth': 7, 'learning_rate': 0.06, 'l2_leaf_reg': 8.0},
}
for name, config in configs.items():
    began = time.time()
    oof = np.full(len(X), np.nan, dtype=np.float32)
    test_pred = np.zeros(len(T), dtype=np.float64)
    scores, iterations = [], []
    params = config.copy()
    if name.startswith('xgb'):
        params.update(n_estimators=2200, learning_rate=0.045, subsample=0.85,
                      colsample_bytree=0.9, tree_method='hist', device='cuda',
                      enable_categorical=True, eval_metric='auc', early_stopping_rounds=120,
                      random_state=SEED, n_jobs=2)
    elif name == 'catboost':
        params.update(loss_function='Logloss', eval_metric='AUC', task_type='GPU', devices='0',
                      random_seed=SEED, thread_count=2, allow_writing_files=False)
    print('START', name, params, flush=True)
    try:
        for f, (tr, va) in enumerate(splits):
            if time.time() - START > 4800:
                raise TimeoutError('Round one exceeded its 80 minute training budget')
            if name == 'linear':
                preprocess = ColumnTransformer([
                    ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), nums),
                    ('categorical', OneHotEncoder(handle_unknown='ignore', dtype=np.float32), cats)
                ], sparse_threshold=1.0)
                model = make_pipeline(preprocess, LogisticRegression(**params, random_state=SEED))
                model.fit(X.iloc[tr], y[tr])
                valid_pred = model.predict_proba(X.iloc[va])[:, 1]
                fold_test = model.predict_proba(T)[:, 1]
                iterations.append(int(model[-1].n_iter_.max()))
            elif name.startswith('xgb'):
                model = XGBClassifier(**params)
                # A CPU fallback would violate the execution contract.
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', message='.*(?:No visible GPU|not compiled with CUDA).*')
                    model.fit(Xtree.iloc[tr], y[tr], eval_set=[(Xtree.iloc[va], y[va])], verbose=False)
                    valid_pred = model.predict_proba(Xtree.iloc[va])[:, 1]
                    fold_test = model.predict_proba(Ttree)[:, 1]
                iterations.append(int(model.best_iteration) + 1)
            else:
                model = CatBoostClassifier(**params)
                model.fit(X.iloc[tr], y[tr], cat_features=cats, eval_set=(X.iloc[va], y[va]),
                          early_stopping_rounds=120, verbose=250)
                valid_pred = model.predict_proba(X.iloc[va])[:, 1]
                fold_test = model.predict_proba(T)[:, 1]
                iterations.append(int(model.tree_count_))
            oof[va] = valid_pred
            test_pred += fold_test / len(splits)
            scores.append(float(roc_auc_score(y[va], valid_pred)))
            print(name, 'fold', f, 'AUC', scores[-1], 'iterations', iterations[-1], flush=True)
            del model
            gc.collect()
        assert np.isfinite(oof).all()
        predictions[name + '_oof'] = oof
        predictions[name + '_test'] = test_pred.astype(np.float32)
        score = float(roc_auc_score(y, oof))
        records.append({'run_id': name, 'status': 'complete', 'hypothesis': name,
                        'feature_recipe': 'raw features; ID excluded', 'params': json.dumps(params),
                        'seed': SEED, 'split': 'stratified-3fold-v1', 'fingerprint': fingerprint,
                        'versions': json.dumps(versions), 'location': 'Kaggle GPU',
                        'seconds': time.time() - began, 'fold_auc': json.dumps(scores),
                        'fold_std': float(np.std(scores)), 'oof_auc': score,
                        'iterations': json.dumps(iterations), 'prediction_keys': name + '_oof,' + name + '_test'})
        persist()
        save_submission(name, test_pred)
        print('COMPLETE', name, score, 'seconds', time.time() - began, flush=True)
    except Exception as error:
        records.append({'run_id': name, 'status': 'failed', 'reason': repr(error), 'seconds': time.time() - began})
        persist()
        raise

# Select blend weights on folds 0/1, confirm once on untouched fold 2.
names = list(configs)
P = np.column_stack([predictions[n + '_oof'] for n in names])
choose = fold_id != 2
check = ~choose
best = max(range(len(names)), key=lambda j: roc_auc_score(y[choose], P[choose, j]))
weights = np.eye(len(names))[best]
selection_score = roc_auc_score(y[choose], P[choose] @ weights)
for _ in range(2):
    next_weights, next_score = weights, selection_score
    for j in range(len(names)):
        for alpha in [0.1, 0.25, 0.5]:
            candidate = weights * (1 - alpha) + np.eye(len(names))[j] * alpha
            candidate_score = roc_auc_score(y[choose], P[choose] @ candidate)
            if candidate_score > next_score + 1e-6:
                next_weights, next_score = candidate, candidate_score
    if next_score <= selection_score + 1e-6:
        break
    weights, selection_score = next_weights, next_score
oof = P @ weights
test_pred = sum(weights[j] * predictions[n + '_test'] for j, n in enumerate(names))
predictions.update(blend_oof=oof.astype(np.float32), blend_test=test_pred.astype(np.float32))
records.append({'run_id': 'blend', 'status': 'complete', 'hypothesis': 'complementary errors',
                'params': json.dumps(dict(zip(names, weights.tolist()))), 'seed': SEED,
                'split': 'stratified-3fold-v1; weights selected folds 0/1; check fold 2',
                'fingerprint': fingerprint, 'versions': json.dumps(versions), 'location': 'Kaggle',
                'oof_auc': float(roc_auc_score(y, oof)),
                'check_auc': float(roc_auc_score(y[check], oof[check])),
                'best_base_check_auc': float(roc_auc_score(y[check], P[check, best])),
                'prediction_keys': 'blend_oof,blend_test'})
# A single shared OOF matrix permits exploratory blending, not an unbiased nested estimate.
records[-1]['validation_note'] = 'Blend check is exploratory; shared CV training rows cross meta-fold boundaries.'
persist()
save_submission('blend', test_pred)
print(pd.DataFrame(records).to_string(index=False), flush=True)
print('ROUND COMPLETE', time.time() - START, flush=True)
