"""Kaggle cumulative modeling: validated additive recipe and archived diversity stage.

Run remotely with `node kaggle.mjs launch-api`. No credentials belong here.
"""
import os
os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
from itertools import combinations
import signal
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler, TargetEncoder
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree
from scipy.special import expit, logit
import lightgbm as lgb
from catboost import CatBoostClassifier
import torch
from torch import nn
from xgboost import XGBClassifier

START = time.monotonic()
ROUND = int(os.environ.get('FRAUD_ROUND', '7'))
assert ROUND in (5, 6, 7, 8, 9, 10, 11)
PREFIX = f'r{ROUND}_'
SPLIT_SEED = int(os.environ.get('FRAUD_SPLIT_SEED', '42' if ROUND >= 10 else '20261104'))
ENCODING_SEED, STOP_SEED, MODEL_SEED = 20261104, 20261104, 20261103
OUT = Path('/kaggle/working')
COMP = next(p.parent for p in Path('/kaggle/input').rglob('train.csv')
            if (p.parent / 'sample_submission.csv').exists())
SOURCE = next(Path('/kaggle/input').rglob('credit_card_fraud_2026.csv'))
gpu = (subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                      capture_output=True, text=True, check=True).stdout.strip()
       if ROUND in (5, 8, 11) else 'Kaggle CPU: LightGBM and logistic residual boosting')
print('GPU', gpu, flush=True)
train, test = pd.read_csv(COMP / 'train.csv'), pd.read_csv(COMP / 'test.csv')
original, sample = pd.read_csv(SOURCE), pd.read_csv(COMP / 'sample_submission.csv')
assert train.id.is_unique and test.id.is_unique
assert sample.columns.tolist() == ['id', 'is_fraud']
assert np.array_equal(test.id, sample.id)
assert not set(train.id).intersection(test.id)
assert set(train.is_fraud.unique()) == {0, 1}
features = train.drop(columns=['id', 'is_fraud']).columns.tolist()
assert set(original.columns) - {'transaction_id', 'is_fraud'} == set(features)
X, T, S = train[features].copy(), test[features].copy(), original[features].copy()
y, sy = train.is_fraud.to_numpy(dtype=np.int8), original.is_fraud.to_numpy(dtype=np.int8)
cats = X.select_dtypes(include=['object', 'category']).columns.tolist()
nums = [c for c in features if c not in cats]
for frame in (X, T, S):
    for c in cats:
        frame[c] = frame[c].fillna('__MISSING__').astype(str)
    for c in nums:
        frame[c] = frame[c].astype('float32')
    assert not frame.isna().any().any(), 'Review unexpected missing values before fitting'
    assert np.isfinite(frame[nums].to_numpy()).all()

# Hash normalized feature values only. No source copy of any competition row may train a model.
h_train = pd.util.hash_pandas_object(X, index=False)
h_test = pd.util.hash_pandas_object(T, index=False)
h_source = pd.util.hash_pandas_object(S, index=False)
overlap_train, overlap_test = h_source.isin(h_train), h_source.isin(h_test)
source_duplicates = h_source.duplicated(keep=False)
keep = ~(overlap_train | overlap_test | source_duplicates)
source_audit = {
    'version': 5, 'rows_before': len(S), 'positives_before': int(sy.sum()),
    'feature_matches_train': int(overlap_train.sum()), 'feature_matches_test': int(overlap_test.sum()),
    'duplicate_source_rows_removed': int(source_duplicates.sum()),
    'rows_retained': int(keep.sum()), 'positives_retained': int(sy[keep.to_numpy()].sum()),
}
# Report conflicts for matching train examples without ever using their labels as source data.
train_labels = dict(zip(h_train.to_numpy(), y))
source_audit['overlapping_label_conflicts'] = sum(
    int(label) != int(train_labels[h]) for h, label in zip(h_source, sy) if h in train_labels)
S, sy = S.loc[keep].reset_index(drop=True), sy[keep.to_numpy()]
assert len(S) > 0 and set(np.unique(sy)) == {0, 1}
print('SOURCE_AUDIT', json.dumps(source_audit), flush=True)

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

fingerprints = {name: digest(path) for name, path in
                [('train', COMP / 'train.csv'), ('test', COMP / 'test.csv'), ('source', SOURCE)]}
assert fingerprints['source'] == '4e32b1ad4880cae452d1f2e5aa53224d38eb913c185455c00a3759df5eb3da61'
versions = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'catboost', 'torch', 'lightgbm']}
if ROUND in (5, 8):
    assert torch.cuda.is_available(), 'Neural training requires CUDA; no CPU fallback'
torch.set_num_threads(2 if ROUND in (5, 8, 11) else 4)
if ROUND == 8:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps',
                    'tabm==0.0.3', 'rtdl-num-embeddings==0.0.12'], check=True, timeout=180)
    from tabm import TabM
    versions['tabm'] = importlib.metadata.version('tabm')
folds = list(StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED).split(X, y))
fold_id = np.full(len(y), -1, dtype=np.int8)
for f, (_, va) in enumerate(folds):
    fold_id[va] = f
assert np.all(fold_id >= 0)
summary = {'round': ROUND, 'code_sha256': hashlib.sha256(Path(__file__).read_text().split('\"\"\"Kaggle cumulative modeling:', 1)[1].encode()).hexdigest(),
           'fold_sha256': hashlib.sha256(fold_id.tobytes()).hexdigest(),
           'encoding_seed': ENCODING_SEED, 'stopping_seed': STOP_SEED, 'source': source_audit, 'fingerprints': fingerprints,
           'versions': versions, 'gpu': gpu, 'split_seed': SPLIT_SEED, 'folds': 5,
           'validation': 'Outer stratified 5-fold; inner holdout stopping then full outer-training refit',
           'selection_note': 'All model families receive the same cumulative features; no feature-pack ablations.',
           'positive_counts_by_fold': [int(y[va].sum()) for _, va in folds]}
predictions = {'train_id': train.id.to_numpy(), 'test_id': test.id.to_numpy(), 'target': y, 'fold': fold_id}
records = []

def persist():
    np.savez_compressed(OUT / 'predictions.tmp.npz', **predictions)
    (OUT / 'predictions.tmp.npz').replace(OUT / 'predictions.npz')
    pd.DataFrame(records).to_csv(OUT / 'experiments.csv', index=False)
    (OUT / 'summary.tmp.json').write_text(json.dumps(summary, indent=2, default=str))
    (OUT / 'summary.tmp.json').replace(OUT / 'summary.json')

def timeout_handler(*_):
    raise TimeoutError('Round reached its bounded compute limit; completed folds are checkpointed')

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(6900 if ROUND >= 10 else 3600)

# Independent source-only representations never access competition targets.
source_continuous = [c for c in nums if S[c].nunique() > 12]
source_scaler = StandardScaler().fit(S[source_continuous])
source_z = source_scaler.transform(S[source_continuous]).astype('float32')
source_pca = PCA(n_components=min(6, len(source_continuous)), random_state=20261104).fit(source_z)
source_tree = cKDTree(source_z)
source_support = {c: np.sort(S[c].unique()).astype('float64') for c in source_continuous}

FLAGS = ['is_foreign_transaction', 'is_new_merchant', 'used_vpn', 'ip_country_mismatch',
         'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']

def engineer(frame, pack):
    packs = [pack] if isinstance(pack, str) else pack
    frame = frame.copy()
    if 'source_geometry' in packs:
        z = source_scaler.transform(frame[source_continuous]).astype('float32')
        projected = source_pca.transform(z)
        for j in range(projected.shape[1]):
            frame['source_pca_' + str(j)] = projected[:, j].astype('float32')
        # Soft rates from 16 independent original examples, not presumed ground truth.
        near_rate, near_distance = [], []
        for start in range(0, len(frame), 50000):
            distance, index = source_tree.query(z[start:start + 50000], k=16, workers=2)
            near_rate.append(sy[index].mean(axis=1))
            near_distance.append(distance.mean(axis=1))
        frame['source_knn_rate16'] = np.concatenate(near_rate).astype('float32')
        frame['source_knn_distance16'] = np.concatenate(near_distance).astype('float32')
        for c, values in source_support.items():
            raw = frame[c].to_numpy(dtype='float64')
            right = np.searchsorted(values, raw).clip(0, len(values) - 1)
            left = (right - 1).clip(0, len(values) - 1)
            snap = np.where(abs(raw - values[left]) <= abs(raw - values[right]), values[left], values[right])
            frame[c + '_source_snap'] = snap.astype('float32')
            frame[c + '_source_residual'] = (raw - snap).astype('float32')
            frame[c + '_source_abs_residual'] = abs(raw - snap).astype('float32')
    if 'value_encoding' in packs:
        frame = frame.copy()  # Compact the source feature blocks before extending the matrix.
        # Full prefixes retain more information than isolated decimal digits.
        for c in source_continuous:
            units = np.rint(frame[c].to_numpy(dtype='float64') * 100).astype('int64')
            integer = units // 100
            length = np.floor(np.log10(np.maximum(integer, 1))).astype('int64') + 1
            divisor = np.power(10.0, np.maximum(length - 2, 0))
            values = {'integer': integer, 'tens': units // 1000, 'tenths_prefix': units // 10,
                      'cents_pair': units % 100, 'leading1': length * 10 + integer // np.power(10, length - 1),
                      'leading2': length * 100 + np.floor(integer / divisor).astype('int64')}
            for key, value in values.items():
                frame['digitkey_' + c + '_' + key] = value.astype('float32')
        frame = frame.copy()
    if 'activity' in packs:
        frame['activity_ratio'] = frame.txn_count_last_24h / (frame.hours_since_last_txn + 1)
        frame['log_hours'] = np.log1p(frame.hours_since_last_txn)
        frame['log_txn_count'] = np.log1p(frame.txn_count_last_24h)
    if 'amount' in packs:
        frame['amount_balance'] = frame.amount_usd / (frame.account_balance_usd + 1)
        frame['log_amount'] = np.log1p(frame.amount_usd)
        frame['log_balance'] = np.log1p(frame.account_balance_usd)
    if 'authentication' in packs:
        frame['flag_count'] = frame[FLAGS].sum(axis=1)
        frame['auth_channel'] = frame.auth_method + '|' + frame.channel
        frame['auth_ip_mismatch'] = frame.auth_method + '|' + frame.ip_country_mismatch.astype(str)
    if 'pairs' in packs:
        for left, right in combinations(cats, 2):
            frame['pair_' + left + '_' + right] = frame[left] + '|' + frame[right]
    if 'digits' in packs:
        for c in ['amount_usd', 'account_balance_usd', 'hours_since_last_txn', 'distance_from_home_km']:
            cents = np.rint(frame[c].astype('float64') * 100).astype('int64')
            frame[c + '_hundredths_digit'] = (cents % 10).astype('float32')
            frame[c + '_tenths_digit'] = ((cents // 10) % 10).astype('float32')
            frame[c + '_units_digit'] = ((cents // 100) % 10).astype('float32')
    if 'bins' in packs:
        for c, width in [('amount_usd', 10), ('amount_usd', 50), ('account_balance_usd', 500),
                         ('hours_since_last_txn', 2), ('distance_from_home_km', 5),
                         ('velocity_score', 10), ('merchant_risk_score', 10)]:
            frame[c + '_bin_' + str(width)] = np.floor(frame[c] / width).astype('int32').astype(str)
    return frame


def category_keys(frame):
    keys = frame[cats].copy()
    for left, right in combinations(cats, 2):
        keys['pair_' + left + '_' + right] = frame[left] + '|' + frame[right]
    return keys


def value_keys(frame):
    columns = nums + [c for c in frame if c.startswith('digitkey_')]
    return frame[columns].astype(str)


class FeatureRecipe:
    """Learn maps on the actual fit partition; cross-fit supervised training features."""
    def __init__(self, pack, encoding_seed=ENCODING_SEED):
        self.packs = [pack] if isinstance(pack, str) else pack
        self.encoding_seed = encoding_seed
        self.tables = {}
        self.encoder = None
        self.onehot = None
        self.spline = None
        self.numeric_encoder = None

    def fit_transform(self, frame, labels):
        self.tables = {}
        learned = set(self.packs) & {'frequency', 'groupstats', 'distribution', 'target', 'source_reference'}
        keys = category_keys(frame) if learned else None
        if 'frequency' in self.packs:
            for c in keys:
                self.tables['frequency_' + c] = (c, keys[c].value_counts(normalize=True), 0.0)
        if 'groupstats' in self.packs:
            for c in cats:
                self.tables['group_count_' + c] = (c, frame.groupby(c).size(), 0.0)
                for value in ['amount_usd', 'velocity_score', 'distance_from_home_km', 'merchant_risk_score']:
                    grouped = frame.groupby(c)[value].agg(['mean', 'std'])
                    for statistic in ['mean', 'std']:
                        name = 'group_' + c + '_' + value + '_' + statistic
                        fallback = frame[value].mean() if statistic == 'mean' else frame[value].std()
                        self.tables[name] = (c, grouped[statistic], float(fallback))
            for value in ['amount_usd', 'velocity_score']:
                grouped = frame.groupby('merchant_category')[value].agg(['min', 'max', 'nunique'])
                for statistic in ['min', 'max', 'nunique']:
                    self.tables['merchant_' + value + '_' + statistic] = ('merchant_category', grouped[statistic], 0.0)
        if 'distribution' in self.packs:
            for c in ['merchant_category', 'auth_method', 'channel']:
                for value in ['amount_usd', 'velocity_score']:
                    grouped = frame.groupby(c)[value].quantile([0.25, 0.5, 0.75]).unstack()
                    for q in [0.25, 0.5, 0.75]:
                        self.tables[f'quantile_{c}_{value}_{q}'] = (c, grouped[q], float(frame[value].quantile(q)))
                bucket = pd.cut(frame.amount_usd, [0, 25, 50, 100, 250, np.inf], right=False, labels=False)
                histogram = pd.crosstab(frame[c], bucket, normalize='index')
                for b in range(5):
                    rates = histogram[b] if b in histogram else pd.Series(0.0, index=histogram.index)
                    self.tables[f'hist_{c}_amount_{b}'] = (c, rates, float((bucket == b).mean()))
        if 'source_reference' in self.packs:
            source_keys = category_keys(S)
            prior = float(sy.mean())
            for c in source_keys:
                aggregate = pd.DataFrame({'key': source_keys[c], 'target': sy}).groupby('key').target.agg(['sum', 'count'])
                rate = (aggregate['sum'] + 100 * prior) / (aggregate['count'] + 100)
                self.tables['source_rate_' + c] = (c, rate, prior)
                self.tables['source_count_' + c] = (c, aggregate['count'], 0.0)
        training_te = None
        if 'target' in self.packs:
            self.encoder = TargetEncoder(target_type='binary', smooth=100.0, cv=5,
                                         shuffle=True, random_state=self.encoding_seed)
            training_te = self.encoder.fit_transform(keys, labels)
        if 'onehot_features' in self.packs:
            self.onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
            self.onehot.fit(frame[cats])
        if 'spline_features' in self.packs:
            self.spline_columns = [c for c in nums if frame[c].nunique() > 12]
            self.spline = SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation='constant')
            self.spline.fit(frame[self.spline_columns])
        numeric_te = None
        if 'value_encoding' in self.packs:
            self.numeric_encoder = TargetEncoder(target_type='binary', smooth=20.0, cv=5,
                                                  shuffle=True, random_state=self.encoding_seed)
            numeric_te = self.numeric_encoder.fit_transform(value_keys(frame), labels)
        return self._apply(frame, keys, training_te, numeric_te)

    def transform(self, frame):
        keys = category_keys(frame) if self.tables or self.encoder is not None else None
        encoded = self.encoder.transform(keys) if self.encoder is not None else None
        numeric_te = self.numeric_encoder.transform(value_keys(frame)) if self.numeric_encoder is not None else None
        return self._apply(frame, keys, encoded, numeric_te)

    def _apply(self, frame, keys, encoded, numeric_te=None):
        extra = {}
        for name, (column, mapping, fallback) in self.tables.items():
            extra[name] = keys[column].map(mapping).fillna(fallback).to_numpy(dtype='float32')
        if 'groupstats' in self.packs:
            for c in cats:
                for value in ['amount_usd', 'velocity_score', 'distance_from_home_km', 'merchant_risk_score']:
                    mean = extra['group_' + c + '_' + value + '_mean']
                    extra['relative_' + c + '_' + value] = frame[value].to_numpy() / (np.abs(mean) + 1)
        if encoded is not None:
            for j, c in enumerate(keys.columns):
                extra['target_mean_' + c] = encoded[:, j].astype('float32')
        if self.onehot is not None:
            values = self.onehot.transform(frame[cats])
            for j, name in enumerate(self.onehot.get_feature_names_out(cats)):
                extra['onehot_' + name] = values[:, j]
        if self.spline is not None:
            values = self.spline.transform(frame[self.spline_columns]).astype('float32')
            for j in range(values.shape[1]):
                extra['spline_' + str(j)] = values[:, j]
        if numeric_te is not None:
            for j, c in enumerate(self.numeric_encoder.feature_names_in_):
                extra['value_target_' + c] = numeric_te[:, j].astype('float32')
        if extra:
            frame = pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)
        assert frame.shape[1] <= (1536 if ROUND == 11 else 512), 'Keep the cumulative matrix bounded'
        numeric = frame.select_dtypes(include='number')
        assert not np.isinf(numeric.to_numpy()).any()
        return frame


# A unique-category test catches accidental fit().transform() target leakage.
toy_x = np.array([['category_' + str(i)] for i in range(20)], dtype=object)
toy_y = np.array([0, 1] * 10)
toy_encoder = TargetEncoder(target_type='binary', smooth=0, cv=5, shuffle=True, random_state=SPLIT_SEED)
assert np.allclose(toy_encoder.fit_transform(toy_x, toy_y), 0.5)
print('TARGET_ENCODING_SELF_CHECK passed', flush=True)

ALL_PACKS = ['activity', 'amount', 'authentication', 'digits', 'pairs', 'frequency',
             'groupstats', 'distribution', 'target', 'source_reference', 'bins',
             'onehot_features', 'spline_features', 'source_geometry']
configs = [
    dict(name='xgb_regularized', family='xgb', pack=ALL_PACKS,
         params=dict(max_depth=2, min_child_weight=80, reg_lambda=30, colsample_bytree=1.0),
         hypothesis='Stronger regularization reduces noise from the full cumulative feature union'),
    dict(name='catboost', family='cat', pack=ALL_PACKS,
         hypothesis='Symmetric GPU trees provide different errors with the same cumulative features'),
    dict(name='resmlp', family='nn', pack=ALL_PACKS,
         hypothesis='Residual GPU neural network adds smooth nonlinear model diversity'),
    dict(name='xgb_interactions', family='xgb', pack=ALL_PACKS,
         params=dict(max_depth=3, min_child_weight=80, reg_lambda=30, colsample_bytree=1.0),
         hypothesis='Slightly deeper regularized trees use interactions in the full feature union'),
]
if ROUND >= 6:
    ALL_PACKS.append('value_encoding')
    configs = [dict(name='glm_boost', family='glm_boost', pack=ALL_PACKS,
                    hypothesis='Logistic additive model plus four-leaf residual trees with all cumulative features')]
if ROUND in (7, 9):
    configs = [dict(name='glm_encoding_seed', family='glm_boost', pack=ALL_PACKS,
                    encoding_seed=SPLIT_SEED + (101 if ROUND == 7 else 202),
                    hypothesis='Vary cross-fitted encoding partitions while retaining all features and model parameters')]
if ROUND == 8:
    configs = [dict(name='tabm', family='tabm', pack=ALL_PACKS,
                    hypothesis='TabM with numeric embeddings and an additive skip improves neural diversity on the full recipe')]
summary['feature_packs'] = ALL_PACKS
summary['inspiration'] = {
    'url': 'https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm',
    'adaptation': 'Shared cumulative features, source geometry, diverse GPU trees and neural net, fixed blend before learned stacking',
    'next_stages': ['LightGBM and TabM/RealMLP candidates',
                    'Fully nested 5x5 base predictions for an isolated logistic stack',
                    'Fold-isolated teacher/student pseudo-labeling if stacking is useful',
                    'Seed averaging and full-data refits of validated recipes'],
    'limits': '60 minutes remote training; no architecture or feature ablation grid; no local training',
}
if ROUND == 6:
    summary['inspiration']['dataset_specific_source'] = 'https://www.kaggle.com/code/yashteotia/s6e11-beginner-expert-every-step-measured'
    summary['inspiration']['next_stages'] = [
        'Average cross-fitting encoding seeds for the validated additive model',
        'Evaluate a TabM or RealMLP model with the same cumulative feature union on Kaggle GPU',
        'Build an outer-isolated regularized logistic stack only after confirming complementary base errors',
        'Test fold-isolated pseudo-labeling and full-data refits after stack validation',
    ]
    summary['inspiration']['default_recipe_note'] = (
        'Default to the complete validated GLM-plus-trees recipe. The separate tiny-tree recipe '
        'exceeded the first batch compute budget; its incomplete OOF predictions are excluded.')
REFERENCE = {'oof_auc': 0.9473149578873743,
             'fold_auc': json.dumps([0.949990446837017, 0.9471297551517166, 0.9467301125422471,
                                     0.94575816900143, 0.9469430104213756])}
summary['reference_digit_auc'] = 0.9476976236517467
if ROUND >= 7:
    REFERENCE = {'oof_auc': 0.9503946497366003,
                 'fold_auc': json.dumps([0.9528310988506099, 0.9493739824212809, 0.9497439700881307,
                                         0.9497787829524549, 0.9502864218779998])}
    summary['reference_model'] = 'r6_glm_boost'
    summary['reference_current_auc'] = REFERENCE['oof_auc']

def preprocessing(frame, encoding):
    categorical = frame.select_dtypes(include='object').columns.tolist()
    numeric = [c for c in frame if c not in categorical]
    if encoding == 'onehot':
        return ColumnTransformer([
            ('numeric', SimpleImputer(strategy='median'), numeric),
            ('categorical', OneHotEncoder(handle_unknown='ignore', dtype=np.float32), categorical),
        ], sparse_threshold=1.0)
    continuous = [c for c in numeric if frame[c].nunique() > 12]
    discrete = [c for c in numeric if c not in continuous]
    return ColumnTransformer([
        ('smooth', make_pipeline(SplineTransformer(n_knots=5, degree=3, include_bias=False,
                                                   extrapolation='constant', sparse_output=True),
                                  StandardScaler(with_mean=False)), continuous),
        ('discrete', StandardScaler(), discrete),
        ('categorical', OneHotEncoder(handle_unknown='ignore', dtype=np.float32), categorical),
    ], sparse_threshold=1.0)

def encode_native(fit, *others):
    fit = fit.copy()
    others = [frame.copy() for frame in others]
    for c in fit.select_dtypes(include='object'):
        dtype = pd.CategoricalDtype(sorted(fit[c].unique()))
        fit[c] = fit[c].astype(dtype)
        for frame in others:
            frame[c] = frame[c].astype(dtype)
    return (fit, *others)

class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                   nn.Dropout(0.15), nn.Linear(width, width))

    def forward(self, x):
        return x + self.block(x)


class TabularResidual(nn.Module):
    def __init__(self, n_numeric, cardinalities, prior):
        super().__init__()
        dimensions = [min(16, max(2, int(c ** 0.5))) for c in cardinalities]
        self.embeddings = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cardinalities, dimensions)])
        self.input = nn.Linear(n_numeric + sum(dimensions), 128)
        self.blocks = nn.Sequential(nn.SiLU(), ResidualBlock(128), ResidualBlock(128),
                                    nn.LayerNorm(128), nn.SiLU())
        self.output = nn.Linear(128, 1)
        nn.init.constant_(self.output.bias, float(logit(prior)))

    def forward(self, numerical, categorical):
        x = torch.cat([numerical] + [e(categorical[:, j]) for j, e in enumerate(self.embeddings)], dim=1)
        return self.output(self.blocks(self.input(x))).squeeze(1)


class NeuralEstimator:
    def __init__(self, seed):
        self.seed = seed

    def tensorize(self, frame):
        numeric = self.scaler.transform(frame[self.numeric]).astype('float32').clip(-10, 10)
        categorical = np.column_stack([frame[c].map(self.maps[c]).fillna(0).to_numpy(dtype='int64')
                                       for c in self.categorical])
        return torch.as_tensor(numeric, device='cuda'), torch.as_tensor(categorical, device='cuda')

    def fit(self, frame, labels, stop=None, stop_y=None, epochs=None):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.n_features_in_ = frame.shape[1]
        self.categorical = frame.select_dtypes(include='object').columns.tolist()
        self.numeric = [c for c in frame if c not in self.categorical]
        self.scaler = StandardScaler().fit(frame[self.numeric])
        self.maps = {c: {v: j + 1 for j, v in enumerate(sorted(frame[c].unique()))} for c in self.categorical}
        self.net = TabularResidual(len(self.numeric), [len(self.maps[c]) + 1 for c in self.categorical], labels.mean()).cuda()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.0007, weight_decay=0.01)
        data = self.tensorize(frame)
        target = torch.as_tensor(labels.astype('float32'), device='cuda')
        validation = self.tensorize(stop) if stop is not None else None
        best_score, best_epoch = -np.inf, 1
        for epoch in range(1, (epochs or 35) + 1):
            self.net.train()
            order = torch.randperm(len(labels), device='cuda')
            for index in order.split(4096):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(self.net(data[0][index], data[1][index]), target[index])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
            if validation is not None:
                score = roc_auc_score(stop_y, self.predict_tensors(validation))
                if score > best_score:
                    best_score, best_epoch = float(score), epoch
                if epoch - best_epoch >= 6:
                    break
        self.rounds_ = epochs or best_epoch
        self.inner_auc_ = None if validation is None else best_score
        del data, target, validation
        return self

    def predict_tensors(self, data):
        self.net.eval()
        with torch.inference_mode():
            output = [self.net(data[0][i:i + 16384], data[1][i:i + 16384]).sigmoid().cpu().numpy()
                      for i in range(0, len(data[0]), 16384)]
        return np.concatenate(output)

    def predict_proba(self, frame):
        positive = self.predict_tensors(self.tensorize(frame))
        return np.column_stack([1 - positive, positive])


class TabularEnsemble(nn.Module):
    """TabM with per-feature numeric/category embeddings and a shared additive path."""
    def __init__(self, n_numeric, cardinalities, selected, prior):
        super().__init__()
        dimensions = [min(16, max(2, int(c ** 0.5))) for c in cardinalities]
        self.categories = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(cardinalities, dimensions)])
        self.selected = selected
        self.numeric_weight = nn.Parameter(torch.randn(len(selected), 8) * 0.1)
        self.numeric_bias = nn.Parameter(torch.linspace(-2, 2, 8).repeat(len(selected), 1))
        width = n_numeric + sum(dimensions) + len(selected) * 8
        self.tabm = TabM.make(n_num_features=width, d_out=1, n_blocks=2, d_block=192,
                             dropout=0.1, k=16, arch_type='tabm-mini', start_scaling_init='normal')
        self.additive = nn.Linear(n_numeric, 1)
        nn.init.zeros_(self.additive.weight)
        nn.init.constant_(self.additive.bias, float(logit(prior)))
        if self.tabm.output.bias is not None:
            nn.init.zeros_(self.tabm.output.bias)

    def forward(self, numeric, categorical):
        embedded = torch.relu(numeric[:, self.selected, None] * self.numeric_weight + self.numeric_bias).flatten(1)
        inputs = torch.cat([numeric, embedded] + [e(categorical[:, j]) for j, e in enumerate(self.categories)], dim=1)
        return self.tabm(inputs).squeeze(-1) + self.additive(numeric)


class TabMEstimator(NeuralEstimator):
    def numeric_values(self, frame):
        values = frame[self.numeric].to_numpy(dtype='float32', copy=True)
        values = np.sign(values) * np.log1p(np.abs(values))
        for j, c in enumerate(self.numeric):
            if c.startswith(('target_mean_', 'value_target_', 'source_rate_')):
                values[:, j] = logit(frame[c].to_numpy().clip(1e-5, 1 - 1e-5))
        return values

    def tensorize(self, frame):
        numeric = self.scaler.transform(self.numeric_values(frame)).astype('float32').clip(-10, 10)
        categorical = np.column_stack([frame[c].map(self.maps[c]).fillna(0).to_numpy(dtype='int64')
                                       for c in self.categorical])
        return torch.as_tensor(numeric, device='cuda'), torch.as_tensor(categorical, device='cuda')

    def fit(self, frame, labels, stop=None, stop_y=None, epochs=None):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        self.n_features_in_ = frame.shape[1]
        self.categorical = frame.select_dtypes(include='object').columns.tolist()
        self.numeric = [c for c in frame if c not in self.categorical]
        self.scaler = StandardScaler().fit(self.numeric_values(frame))
        self.maps = {c: {v: j + 1 for j, v in enumerate(sorted(frame[c].unique()))} for c in self.categorical}
        selected = [self.numeric.index(c) for c in source_continuous if c in self.numeric]
        self.net = TabularEnsemble(len(self.numeric), [len(self.maps[c]) + 1 for c in self.categorical], selected, labels.mean()).cuda()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.001, weight_decay=0.0003)
        data = self.tensorize(frame)
        target = torch.as_tensor(labels.astype('float32'), device='cuda')
        validation = self.tensorize(stop) if stop is not None else None
        best_score, best_epoch, best_state = -np.inf, 1, None
        for epoch in range(1, (epochs or 40) + 1):
            self.net.train()
            order = torch.randperm(len(labels), device='cuda')
            for index in order.split(2048):
                optimizer.zero_grad(set_to_none=True)
                logits = self.net(data[0][index], data[1][index])
                assert logits.shape == (len(index), 16)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target[index, None].expand_as(logits))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
            if validation is not None:
                score = roc_auc_score(stop_y, self.predict_tensors(validation))
                print('TABM_EPOCH', epoch, float(score), flush=True)
                if score > best_score:
                    best_score, best_epoch = float(score), epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                if epoch - best_epoch >= 8:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.rounds_ = epochs or best_epoch
        self.inner_auc_ = None if validation is None else best_score
        del data, target, validation, best_state
        return self

    def predict_tensors(self, data):
        self.net.eval()
        with torch.inference_mode():
            output = [self.net(data[0][i:i + 4096], data[1][i:i + 4096]).sigmoid().mean(dim=1).cpu().numpy()
                      for i in range(0, len(data[0]), 4096)]
        return np.concatenate(output)


class SmallTreeEstimator:
    """Optional additive logit initialization followed by tiny residual trees."""
    def __init__(self, seed, use_glm):
        self.seed, self.use_glm = seed, use_glm

    def glm_design(self, frame, fitting=False):
        numeric = frame[self.numeric].to_numpy(dtype='float32', copy=True)
        # Stabilize large numeric prefixes without discarding any existing feature.
        numeric = np.sign(numeric) * np.log1p(np.abs(numeric))
        for j, c in enumerate(self.numeric):
            if c.startswith(('target_mean_', 'value_target_', 'source_rate_')):
                numeric[:, j] = logit(frame[c].to_numpy().clip(1e-5, 1 - 1e-5))
        categorical = np.column_stack([frame[c].map(self.maps[c]).fillna(-1).to_numpy(dtype='float32')
                                       for c in self.categorical])
        design = np.column_stack([numeric, categorical])
        if fitting:
            self.scaler = StandardScaler().fit(design)
        return self.scaler.transform(design)

    def fit(self, frame, labels, stop=None, stop_y=None, rounds=None):
        self.categorical = frame.select_dtypes(include='object').columns.tolist()
        self.numeric = [c for c in frame if c not in self.categorical]
        self.maps = {c: {v: j for j, v in enumerate(sorted(frame[c].unique()))} for c in self.categorical}
        self.dtypes = {c: pd.CategoricalDtype(sorted(frame[c].unique())) for c in self.categorical}
        initial, initial_stop = None, None
        if self.use_glm:
            self.glm = LogisticRegression(C=0.1, solver='newton-cholesky', max_iter=100, tol=1e-7)
            design = self.glm_design(frame, fitting=True)
            with warnings.catch_warnings():
                warnings.filterwarnings('error', category=ConvergenceWarning)
                self.glm.fit(design, labels)
            initial = self.glm.decision_function(design)
            del design
            if stop is not None:
                initial_stop = self.glm.decision_function(self.glm_design(stop))
        fit = lgb.Dataset(self.tree_design(frame), label=labels, init_score=initial,
                          feature_name=[f'f{j}' for j in range(frame.shape[1])])
        valid = [] if stop is None else [lgb.Dataset(self.tree_design(stop), label=stop_y,
                                                    init_score=initial_stop, reference=fit)]
        params = dict(objective='binary', metric='auc', num_leaves=4, max_depth=-1,
                      learning_rate=0.04, min_data_in_leaf=150, lambda_l2=20,
                      feature_fraction=1.0, verbosity=-1, num_threads=4,
                      device_type='cpu', seed=self.seed, deterministic=True, force_col_wise=True)
        self.booster = lgb.train(params, fit, num_boost_round=rounds or 3500,
                                 valid_sets=valid,
                                 callbacks=[] if rounds is not None else [lgb.early_stopping(150, verbose=False)])
        self.rounds_ = rounds or self.booster.best_iteration
        self.inner_auc_ = None if stop is None else float(self.booster.best_score['valid_0']['auc'])
        if self.use_glm:
            print('GLM_CONVERGED', int(self.glm.n_iter_[0]), flush=True)
        return self

    def tree_design(self, frame):
        frame = frame.copy()
        for c, dtype in self.dtypes.items():
            frame[c] = frame[c].astype(dtype)
        frame.columns = [f'f{j}' for j in range(frame.shape[1])]
        return frame

    def predict_proba(self, frame):
        score = self.booster.predict(self.tree_design(frame), raw_score=True)
        if self.use_glm:
            # Dataset init_score is deliberately not stored in the booster.
            score += self.glm.decision_function(self.glm_design(frame))
        positive = expit(score)
        return np.column_stack([1 - positive, positive])


if ROUND == 8:
    smoke = TabularEnsemble(4, [3, 4], [0, 1], 0.1).cuda()
    smoke_logits = smoke(torch.randn(64, 4, device='cuda'), torch.zeros(64, 2, dtype=torch.long, device='cuda'))
    assert smoke_logits.shape == (64, 16)
    smoke_loss = nn.functional.binary_cross_entropy_with_logits(smoke_logits, torch.zeros_like(smoke_logits))
    smoke_loss.backward()
    assert torch.isfinite(smoke_loss) and all(torch.isfinite(p.grad).all() for p in smoke.parameters() if p.grad is not None)
    del smoke, smoke_logits, smoke_loss
    torch.cuda.empty_cache()
    print('TABM_GPU_FORWARD_BACKWARD_SELF_CHECK passed', flush=True)

# Deterministic/source-only expansion is shared by every model; fitted transforms remain fold-local.
XX, TT = engineer(X, ALL_PACKS), engineer(T, ALL_PACKS)
print('STATIC_FEATURES', XX.shape[1], flush=True)


def run(config, seed=MODEL_SEED):
    name = PREFIX + config['name']
    began = time.monotonic()
    scores, rounds, inner_scores, feature_counts = [], [], [], []
    oof = np.full(len(y), np.nan, dtype=np.float32)
    test_pred = np.zeros(len(T), dtype=np.float64)
    pack, source_weight = config.get('pack', 'raw'), config.get('source_weight', 0)
    encoding_seed = config.get('encoding_seed', ENCODING_SEED)
    xx, tt = XX, TT
    family = config.get('family', 'xgb')
    params = dict(max_depth=2, min_child_weight=20, reg_lambda=10, learning_rate=0.045,
                  subsample=0.85, colsample_bytree=0.9, tree_method='hist', device='cuda',
                  eval_metric='auc', enable_categorical=config.get('encoding') != 'onehot',
                  random_state=seed, n_jobs=2)
    params.update(config.get('params', {}))
    print('START', name, json.dumps(config), flush=True)
    progress = summary.setdefault('fold_progress', {}).setdefault(name, {})
    try:
        for f, (tr, va) in enumerate(folds):
            checkpoint_key = 'checkpoint_' + name + '_f' + str(f)
            if str(f) in progress:
                saved = progress[str(f)]
                oof[va] = predictions[checkpoint_key]
                test_pred += predictions['meta_test_f' + str(f)] / 5
                scores.append(saved['auc']); rounds.append(saved['rounds'])
                inner_scores.append(saved['inner_auc']); feature_counts.append(saved['features'])
                print('RESUMED_FOLD', name, f, flush=True)
                continue
            outer_x, outer_y = xx.iloc[tr], y[tr]
            inner_tr, inner_va = train_test_split(np.arange(len(tr)), test_size=0.15,
                                                  stratify=outer_y, random_state=STOP_SEED + f + 1)
            assert not set(tr[inner_tr]).intersection(va)
            assert not set(tr[inner_va]).intersection(va)
            assert set(np.unique(y[va])) == {0, 1}
            if family == 'spline':
                # This fixed recipe has no early-stopping or parameter-selection access to outer labels.
                model = make_pipeline(preprocessing(outer_x, 'spline'),
                                      LogisticRegression(C=0.5, solver='lbfgs', max_iter=600, tol=0.0001))
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', category=ConvergenceWarning)
                    model.fit(outer_x, outer_y)
                vp = model.predict_proba(xx.iloc[va])[:, 1]
                tp = model.predict_proba(tt)[:, 1]
                rounds.append(int(model[-1].n_iter_.max()))
            else:
                def augment(frame, labels):
                    assert source_weight == 0, 'Source data is used as reference features, not appended'
                    return frame, labels, np.ones(len(labels), dtype=np.float32)

                def fit_estimator(fit_frame, labels, stop_frame=None, stop_labels=None, count=None):
                    if family == 'tabm':
                        model = TabMEstimator(seed).fit(fit_frame, labels, stop_frame, stop_labels, count)
                        return model, model.rounds_, model.inner_auc_
                    if family in ('lgb', 'glm_boost'):
                        model = SmallTreeEstimator(seed, family == 'glm_boost').fit(fit_frame, labels, stop_frame, stop_labels, count)
                        return model, model.rounds_, model.inner_auc_
                    if family == 'nn':
                        model = NeuralEstimator(seed).fit(fit_frame, labels, stop_frame, stop_labels, count)
                        return model, model.rounds_, model.inner_auc_
                    if family == 'cat':
                        categorical = fit_frame.select_dtypes(include='object').columns.tolist()
                        model = CatBoostClassifier(iterations=count or 1800, depth=4, learning_rate=0.04,
                            l2_leaf_reg=30, random_strength=1, loss_function='Logloss', eval_metric='AUC',
                            task_type='GPU', devices='0', thread_count=2, random_seed=seed,
                            cat_features=categorical, allow_writing_files=False, verbose=False)
                        model.fit(fit_frame, labels,
                                  **({'eval_set': (stop_frame, stop_labels), 'early_stopping_rounds': 120}
                                     if stop_frame is not None else {}))
                        assert model.get_param('task_type') == 'GPU'
                        rounds = count or int(model.get_best_iteration()) + 1
                        score = model.get_best_score().get('validation', {}).get('AUC')
                        return model, rounds, score
                    # Encode against the current fit categories; unknowns become missing.
                    encoded = encode_native(fit_frame, *([stop_frame] if stop_frame is not None else []))
                    model = XGBClassifier(**params, n_estimators=count or 2200,
                                          **({'early_stopping_rounds': 120} if stop_frame is not None else {}))
                    model.fit(encoded[0], labels, verbose=False,
                              **({'eval_set': [(encoded[1], stop_labels)]} if stop_frame is not None else {}))
                    assert json.loads(model.get_booster().save_config())['learner']['generic_param']['device'].startswith('cuda')
                    return model, count or int(model.best_iteration) + 1, float(model.best_score) if count is None else None

                fit_x, fit_y, fit_w = augment(outer_x.iloc[inner_tr], outer_y[inner_tr])
                stop_x, stop_y = outer_x.iloc[inner_va], outer_y[inner_va]
                recipe = FeatureRecipe(pack, encoding_seed)
                fit_x = recipe.fit_transform(fit_x, fit_y)
                stop_x = recipe.transform(stop_x)
                probe, count, inner_score = fit_estimator(fit_x, fit_y, stop_x, stop_y)
                inner_scores.append(inner_score)
                rounds.append(count)
                if ROUND >= 7:
                    probe_view = encode_native(fit_x, stop_x)[1] if family == 'xgb' else stop_x
                    probe_pred = probe.predict_proba(probe_view)[:, 1].astype('float32')
                    assert len(probe_pred) == len(inner_va) and np.isfinite(probe_pred).all()
                    predictions['meta_index_f' + str(f)] = tr[inner_va].astype('int64')
                    predictions['meta_probe_f' + str(f)] = probe_pred
                del probe, fit_x, fit_y, fit_w, stop_x, recipe
                gc.collect()
                torch.cuda.empty_cache()

                fit_x, fit_y, fit_w = augment(outer_x, outer_y)
                recipe = FeatureRecipe(pack, encoding_seed)
                fit_x = recipe.fit_transform(fit_x, fit_y)
                valid_x, test_x = recipe.transform(xx.iloc[va]), recipe.transform(tt)
                model, _, _ = fit_estimator(fit_x, fit_y, count=count)
                if family == 'xgb':
                    _, valid_z, test_z = encode_native(fit_x, valid_x, test_x)
                else:
                    valid_z, test_z = valid_x, test_x
                vp, tp = model.predict_proba(valid_z)[:, 1], model.predict_proba(test_z)[:, 1]
                if ROUND >= 7:
                    predictions['meta_test_f' + str(f)] = tp.astype('float32')
                feature_counts.append(int(fit_x.shape[1]))
                del fit_x, fit_y, fit_w, valid_z, test_z, valid_x, test_x, recipe
            assert np.isfinite(vp).all() and np.isfinite(tp).all()
            oof[va] = vp
            test_pred += tp / 5
            scores.append(float(roc_auc_score(y[va], vp)))
            print('FOLD', name, f, 'auc', scores[-1], 'rounds', rounds[-1], 'features', feature_counts[-1], flush=True)
            if ROUND >= 10:
                predictions[checkpoint_key] = np.asarray(vp, dtype=np.float32)
                progress[str(f)] = dict(auc=scores[-1], rounds=int(rounds[-1]),
                                        inner_auc=inner_scores[-1], features=feature_counts[-1])
                persist()
            del model
            gc.collect()
            torch.cuda.empty_cache()
        assert np.isfinite(oof).all()
        predictions[name + '_oof'], predictions[name + '_test'] = oof, test_pred.astype(np.float32)
        baseline = REFERENCE if SPLIT_SEED == 20261104 else None
        record = {'run_id': name, 'status': 'complete', 'hypothesis': config['hypothesis'],
                  'config': json.dumps(config), 'parameters': json.dumps(params) if family == 'xgb' else family + ' fixed recipe; see maintained source',
                  'split_seed': SPLIT_SEED, 'model_seed': seed, 'encoding_seed': encoding_seed,
                  'cv': 'stratified-5fold-inner-stopping-refit',
                  'fingerprints': json.dumps(fingerprints), 'versions': json.dumps(versions),
                  'execution': 'Kaggle CPU' if family in ('spline', 'lgb', 'glm_boost') else 'Kaggle GPU',
                  'seconds': time.monotonic() - began, 'fold_auc': json.dumps(scores),
                  'fold_std': float(np.std(scores)), 'oof_auc': float(roc_auc_score(y, oof)),
                  'selected_rounds': json.dumps(rounds), 'inner_auc': json.dumps(inner_scores),
                  'feature_counts': json.dumps(feature_counts),
                  'prediction_keys': name + '_oof,' + name + '_test'}
        if baseline:
            deltas = np.array(scores) - np.array(json.loads(baseline['fold_auc']))
            record.update(delta_vs_baseline=record['oof_auc'] - baseline['oof_auc'],
                          fold_deltas=json.dumps(deltas.tolist()), fold_wins=int((deltas > 0).sum()))
        records.append(record)
        persist()
        print('COMPLETE', name, record['oof_auc'], 'seconds', record['seconds'], flush=True)
        return record
    except Exception as error:
        records.append({'run_id': name, 'status': 'failed', 'reason': repr(error),
                        'seconds': time.monotonic() - began})
        persist()
        print('FAILED', name, repr(error), flush=True)
        if isinstance(error, TimeoutError):
            raise
        return None

if ROUND >= 10:
    # An explicitly attached prior notebook output can resume completed folds.
    resume_path = os.environ.get('FRAUD_RESUME_DIR')
    if resume_path:
        resume = Path(resume_path)
        old = json.loads((resume / 'summary.json').read_text())
        for key in ['fingerprints', 'code_sha256', 'fold_sha256', 'split_seed',
                    'encoding_seed', 'stopping_seed', 'feature_packs']:
            assert old[key] == summary[key], 'Resume mismatch: ' + key
        assert all(old['versions'].get(k) == v for k, v in versions.items()), 'Resume library mismatch'
        with np.load(resume / 'predictions.npz', allow_pickle=False) as saved:
            predictions.update({key: saved[key] for key in saved.files})
        summary['fold_progress'] = old.get('fold_progress', {})
        summary['c1_progress'] = old.get('c1_progress', {})
def run_c1_batch():
    """Fold-first E11/E12/E13; all three learners share one cumulative release."""
    import cupy as cp
    import inspect
    from cuml.linear_model import LogisticRegression as GpuLogistic
    from transformers import GPT2TokenizerFast
    from sklearn.model_selection import KFold
    import xgboost as xgb

    assert torch.cuda.is_available(), 'C1 requires a Kaggle GPU'
    import cuml
    import transformers
    versions.update(cuml=cuml.__version__, cupy=cp.__version__, transformers=transformers.__version__)
    if os.environ.get('FRAUD_RESUME_DIR'):
        assert versions == old['versions'], 'Resume GPU library mismatch'
    revision = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
    tokenizer = GPT2TokenizerFast.from_pretrained('openai-community/gpt2', revision=revision)
    token_columns = ['amount_usd', 'account_balance_usd', 'hours_since_last_txn', 'distance_from_home_km']
    widths = dict(zip(token_columns, [50, 500, 2, 5]))
    token_settings = dict(model='openai-community/gpt2', revision=revision,
                          spelling='one leading space plus original CSV value; no float32 conversion',
                          reference='cdeotte s6e9/common/bpe.py; same leading space, adapted CSV spelling')
    summary.update(feature_release='C1', planned_experiments=['E11', 'E12', 'E13'], tokenizer=token_settings)
    # Label-free unique-value tokenization avoids one million repeated tokenizer calls.
    for path, frame in [(COMP / 'train.csv', XX), (COMP / 'test.csv', TT)]:
        spelling = pd.read_csv(path, usecols=token_columns, dtype=str, keep_default_na=False)
        for c in token_columns:
            values = spelling[c].unique().tolist()
            encoded = tokenizer([' ' + v for v in values], add_special_tokens=False)['input_ids']
            assert all(len(ids) for ids in encoded)
            for n in (1, 2):
                lookup = {v: '_'.join(map(str, ids[:n])) for v, ids in zip(values, encoded)}
                frame[f'bpe{n}_{c}'] = spelling[c].map(lookup).to_numpy()
    del spelling, tokenizer
    cp.cuda.Device(0).use()
    gpu_options = dict(tol=1e-6, max_iter=2000, output_type='numpy', fit_intercept=True)
    if 'penalty_normalized' in inspect.signature(GpuLogistic).parameters:
        gpu_options['penalty_normalized'] = True

    def fit_glm(a, labels, elastic=False):
        free, total = cp.cuda.runtime.memGetInfo()
        assert a.nbytes * 2.5 < free - total * .20, 'GPU memory guard: preserve 20% headroom'
        settings = dict(gpu_options, C=.02 if elastic else .1,
                        penalty='elasticnet' if elastic else 'l2')
        if elastic:
            settings['l1_ratio'] = .5
        model = GpuLogistic(**settings)
        with warnings.catch_warnings():
            warnings.filterwarnings('error', message='.*converg.*')
            model.fit(a, labels.astype('int32'))
        iterations = getattr(model, 'n_iter_', None)
        if iterations is None:
            iterations = getattr(getattr(model, 'solver_model', None), 'num_iters', None)
        assert iterations is not None, 'Cannot verify installed GPU solver convergence'
        iterations = int(np.asarray(iterations).max())
        assert 0 < iterations < settings['max_iter'], 'GPU GLM reached iteration cap'
        coefficient = np.asarray(model.coef_, dtype='float64').reshape(-1)
        intercept = float(np.asarray(model.intercept_).reshape(-1)[0])
        assert np.isfinite(coefficient).all() and np.isfinite(intercept)
        del model
        cp.get_default_memory_pool().free_all_blocks()
        # A line-search exit can occur before the iteration cap. Independently
        # check the penalized logistic KKT conditions instead of trusting that cap.
        device_a = cp.asarray(a)
        w = cp.asarray(coefficient, dtype='float32')
        residual = 1 / (1 + cp.exp(-(device_a @ w + intercept))) - cp.asarray(labels)
        gradient = device_a.T @ residual / len(labels)
        ratio = .5 if elastic else 0.
        strength = 1 / (settings['C'] * len(labels))
        gradient += strength * (1 - ratio) * w
        projected = cp.where(w != 0, cp.abs(gradient + strength * ratio * cp.sign(w)),
                             cp.maximum(cp.abs(gradient) - strength * ratio, 0))
        kkt = max(float(cp.max(projected).get()), abs(float(cp.mean(residual).get())))
        assert kkt < 1e-5, f'GPU GLM stationarity check failed: {kkt}'
        summary.setdefault('solver_checks', []).append(dict(elastic=elastic, rows=len(labels),
            columns=a.shape[1], iterations=iterations, max_kkt_residual=kkt))
        del device_a, w, residual, gradient, projected
        cp.get_default_memory_pool().free_all_blocks()
        print('GPU_GLM_CONVERGED', elastic, iterations, a.shape, 'kkt', kkt, flush=True)
        return coefficient, intercept, iterations

    # Verify C/objective/intercept equivalence before the expensive feature bank.
    rng = np.random.default_rng(20261103)
    small = rng.normal(size=(3000, 12)).astype('float32')
    labels = (rng.random(3000) < expit(small[:, 0] - .5 * small[:, 1] - 2)).astype('int8')
    cpu = LogisticRegression(C=.1, solver='lbfgs', max_iter=2000, tol=1e-10).fit(small, labels)
    coef, bias, _ = fit_glm(small, labels)
    error = float(np.max(np.abs(cpu.decision_function(small) - (small @ coef + bias))))
    assert error < .005, f'GPU/CPU objective mismatch: {error}'
    summary['solver_preflight'] = dict(max_logit_error=error, options=gpu_options, versions=versions.copy())
    del small, labels, cpu
    print('SOLVER_PREFLIGHT', json.dumps(summary['solver_preflight']), flush=True)

    contexts = [
        ('merchant_category', 'merchant_risk_score'), ('is_foreign_transaction', 'ip_country_mismatch'),
        ('merchant_category', 'dec_amount_usd'), ('txn_count_last_24h', 'dec_velocity_score'),
        ('merchant_category', 'customer_age'), ('dec_amount_usd', 'dec_merchant_risk_score'),
        ('dec_hours_since_last_txn', 'dec_velocity_score'), ('customer_age', 'dec_merchant_risk_score'),
        ('is_new_merchant', 'day_of_week'), ('is_ai_generated_scam_attempt', 'dec_velocity_score'),
        ('customer_age', 'card_age_months'), ('time_of_day_hour', 'day_of_week'),
        ('txn_count_last_24h', 'customer_age')]
    # Fail on a mistaken input name before any expensive fit.
    for a, b in contexts:
        assert (a.startswith('dec_') or a in XX) and (b.startswith('dec_') or b in XX), (a, b)
    base_keys = nums + [c for c in XX if c.startswith('digitkey_')]
    object_keys = XX.select_dtypes(include='object').columns.tolist()
    registry = base_keys + object_keys + [f'context_{j}' for j in range(13)]
    assert len(registry) == len(set(registry)) and len(registry) <= 128, len(registry)
    summary['response_key_registry'] = registry
    summary['response_smoothing'] = [1, 5, 50]

    class Bank(FeatureRecipe):
        def prepare(self, frame, fit=False):
            frame = frame.copy()
            if fit:
                self.edges = {c: np.unique(np.quantile(frame[c], np.linspace(0, 1, 11)))[1:-1]
                              for c in ['amount_usd', 'velocity_score', 'merchant_risk_score', 'hours_since_last_txn']}
            dec = {f'dec_{c}': pd.Series(np.searchsorted(edges, frame[c], side='right'), index=frame.index)
                   for c, edges in self.edges.items()}
            for j, (a, b) in enumerate(contexts):
                left = dec[a] if a.startswith('dec_') else frame[a]
                right = dec[b] if b.startswith('dec_') else frame[b]
                frame[f'context_{j}'] = left.astype(str) + '|' + right.astype(str)
            return frame

        @staticmethod
        def aggregate(key, labels):
            return pd.DataFrame({'k': key.to_numpy(), 'y': labels}).groupby('k', sort=False).y.agg(['sum', 'count'])

        @staticmethod
        def rate(key, table, prior, smooth):
            count = key.map(table['count']).fillna(0).to_numpy(dtype='float32')
            sums = key.map(table['sum']).fillna(0).to_numpy(dtype='float32')
            return (sums + smooth * prior) / (count + smooth)

        def responses(self, frame, labels=None):
            extra = {}
            fitting = labels is not None
            if fitting:
                self.prior = float(labels.mean())
                self.response_maps = {}
                inner = list(KFold(5, shuffle=True, random_state=ENCODING_SEED).split(frame))
            for k in registry:
                key = frame[k].astype(str)
                if fitting:
                    table = self.aggregate(key, labels)
                    self.response_maps[k] = table
                else:
                    table = self.response_maps[k]
                values = np.empty((len(frame), 3), dtype='float32')
                if fitting:
                    for fit, val in inner:
                        part = self.aggregate(key.iloc[fit], labels[fit])
                        prior = float(labels[fit].mean())
                        for j, smooth in enumerate([1, 5, 50]):
                            values[val, j] = self.rate(key.iloc[val], part, prior, smooth)
                else:
                    for j, smooth in enumerate([1, 5, 50]):
                        values[:, j] = self.rate(key, table, self.prior, smooth)
                for j, smooth in enumerate([1, 5, 50]):
                    extra[f'bank_{smooth}_{k}'] = values[:, j]
            for c, width in widths.items():
                child = frame[c].astype(str)
                for kind, parent in [('bpe', frame['bpe2_' + c]),
                                     ('bin', frame[c + '_bin_' + str(width)])]:
                    def hierarchical(part, val, lab):
                        prior = float(lab.mean()) if lab is not None else self.prior
                        parent_table = self.aggregate(parent.iloc[part], lab) if lab is not None else self.response_maps[parent.name]
                        child_table = self.aggregate(child.iloc[part], lab) if lab is not None else self.response_maps[c]
                        parent_rate = self.rate(parent.iloc[val], parent_table, prior, 50)
                        count = child.iloc[val].map(child_table['count']).fillna(0).to_numpy(dtype='float32')
                        sums = child.iloc[val].map(child_table['sum']).fillna(0).to_numpy(dtype='float32')
                        return (sums + 20 * parent_rate) / (count + 20)
                    values = np.empty(len(frame), dtype='float32')
                    if fitting:
                        for fit, val in inner:
                            values[val] = hierarchical(fit, val, labels[fit])
                    else:
                        values[:] = hierarchical(None, np.arange(len(frame)), None)
                    extra[f'hier_{kind}_{c}'] = values
            result = pd.concat([frame, pd.DataFrame(extra, index=frame.index)], axis=1)
            assert result.shape[1] <= 1536 and np.isfinite(result.select_dtypes('number').to_numpy()).all()
            return result

        def fit_transform(self, frame, labels):
            prepared = self.prepare(frame, fit=True)
            old = super().fit_transform(prepared, labels)
            return self.responses(old, labels)

        def transform(self, frame):
            return self.responses(super().transform(self.prepare(frame)))

    class Design:
        def raw(self, frame):
            a = frame[self.numeric].to_numpy(dtype='float32', copy=True)
            a = np.sign(a) * np.log1p(np.abs(a))
            for j, c in enumerate(self.numeric):
                if c.startswith(('target_mean_', 'value_target_', 'source_rate_', 'bank_', 'hier_')):
                    a[:, j] = logit(frame[c].to_numpy().clip(1e-6, 1 - 1e-6))
            if self.onehot_columns:
                a = np.column_stack([a, self.onehot.transform(frame[self.onehot_columns])])
            return a

        def fit_transform(self, frame):
            self.numeric = frame.select_dtypes(include='number').columns.tolist()
            self.signed = [c for c in self.numeric if (frame[c] < 0).any()]
            # Original categories already have their retained one-hot channels.
            self.onehot_columns = [c for c in frame.select_dtypes(include='object')
                                   if c not in cats and frame[c].nunique() <= 32]
            if self.onehot_columns:
                self.onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32).fit(frame[self.onehot_columns])
            a = self.raw(frame)
            assert a.shape[1] <= 1536
            self.scaler = StandardScaler().fit(a)
            self.scaler.transform(a, copy=False)
            return a

        def transform(self, frame):
            a = self.raw(frame)
            self.scaler.transform(a, copy=False)
            return a

    # Unique keys must resolve to the cross-fit prior, never their own target.
    toy_keys = pd.Series([f'unique_{i}' for i in range(20)])
    toy_labels = np.array([0, 1] * 10)
    for ft, vl in KFold(5, shuffle=True, random_state=ENCODING_SEED).split(toy_keys):
        table = Bank.aggregate(toy_keys.iloc[ft], toy_labels[ft])
        assert np.allclose(Bank.rate(toy_keys.iloc[vl], table, toy_labels[ft].mean(), 1), toy_labels[ft].mean())
    print('C1_RESPONSE_LEAKAGE_SELF_CHECK passed', flush=True)
    if os.environ.get('FRAUD_SMOKE') == '1':
        ids, _ = train_test_split(np.arange(len(y)), train_size=4096, stratify=y, random_state=MODEL_SEED)
        bank = Bank(ALL_PACKS, ENCODING_SEED)
        frame = bank.fit_transform(XX.iloc[ids], y[ids])
        other = bank.transform(TT.iloc[:128])
        design = Design()
        a = design.fit_transform(frame)
        b = design.transform(other)
        assert np.isfinite(a).all() and np.isfinite(b).all() and a.shape[1] == b.shape[1]
        fit_glm(a, y[ids]); fit_glm(a, y[ids], elastic=True)
        summary.update(status='smoke_complete', semantic_features=frame.shape[1], design_columns=a.shape[1])
        persist()
        print('C1_SMOKE_COMPLETE', json.dumps(summary), flush=True)
        raise SystemExit(0)

    names = ['r11_e11_glm_boost', 'r11_e12_elastic', 'r11_e13_xgb_margin']
    summary['c1_configs'] = dict(l2=dict(C=.1), elastic=dict(C=.02, l1_ratio=.5),
                                lgb=dict(leaves=4, lr=.04, min_leaf=150, l2=20, max_rounds=3500, patience=150),
                                xgb=dict(depth=2, child_weight=80, l2=30, lr=.045, subsample=.85, max_rounds=2200, patience=120))
    progress = summary.setdefault('c1_progress', {})
    # Probe/refit share matrices and the L2 margins across E11 and E13.
    for f, (tr, va) in enumerate(folds):
        if str(f) in progress:
            print('RESUMED_C1_FOLD', f, flush=True)
            continue
        inner_tr, inner_va = train_test_split(tr, test_size=.15, stratify=y[tr], random_state=STOP_SEED + f + 1)
        chosen, inner_auc = {}, {}
        fold_started = time.monotonic()
        for stage, fit_ids, eval_ids in [('probe', inner_tr, inner_va), ('refit', tr, va)]:
            recipe = Bank(ALL_PACKS, ENCODING_SEED)
            fit = recipe.fit_transform(XX.iloc[fit_ids], y[fit_ids])
            evaluation = recipe.transform(XX.iloc[eval_ids])
            design = Design()
            a = design.fit_transform(fit)
            b = design.transform(evaluation)
            host_free = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
            assert a.nbytes * 2 < host_free, 'Host memory guard for model training copies'
            print('C1_RESOURCE', f, stage, fit.shape, a.shape, 'matrix_gb', a.nbytes / 1e9,
                  'host_free_gb', host_free / 1e9, flush=True)
            if stage == 'probe' and f == 0:
                timing = time.monotonic()
                fit_glm(a[:50000], y[fit_ids[:50000]])
                seconds = time.monotonic() - timing
                summary['resource_probe'] = dict(rows=50000, columns=a.shape[1], solver_seconds=seconds,
                                                 note='Resource/convergence check only; no AUC model selection')
                assert seconds < 120, 'Revise full-batch budget after unexpectedly slow solver probe'
            c, intercept, iterations = fit_glm(a, y[fit_ids])
            margins_fit = (a @ c + intercept).astype('float32')
            margins_eval = (b @ c + intercept).astype('float32')
            predictions[f'c1_glm_iterations_{stage}_f{f}'] = np.array([iterations], dtype='int64')
            ec, ei, _ = fit_glm(a, y[fit_ids], elastic=True)
            elastic_eval = expit(b @ ec + ei).astype('float32')
            test_frame = recipe.transform(TT) if stage == 'refit' else None
            glm_test = elastic_test = None
            if test_frame is not None:
                test_design = design.transform(test_frame)
                glm_test = (test_design @ c + intercept).astype('float32')
                elastic_test = expit(test_design @ ec + ei).astype('float32')
                del test_design
            del a, b, design, c, ec, recipe
            gc.collect()
            fit, evaluation, *extra = encode_native(fit, evaluation, *([test_frame] if test_frame is not None else []))
            if extra:
                test_frame = extra[0]
            # LightGBM special-character handling follows the historical f0.. schema.
            for frame in [fit, evaluation] + ([test_frame] if test_frame is not None else []):
                frame.columns = [f'f{j}' for j in range(frame.shape[1])]
            dataset = lgb.Dataset(fit, label=y[fit_ids], init_score=margins_fit)
            valid = [] if stage == 'refit' else [lgb.Dataset(evaluation, label=y[eval_ids], init_score=margins_eval, reference=dataset)]
            lgb_model = lgb.train(dict(objective='binary', metric='auc', num_leaves=4, learning_rate=.04,
                min_data_in_leaf=150, lambda_l2=20, feature_fraction=1., verbosity=-1, num_threads=4,
                seed=MODEL_SEED, deterministic=True, force_col_wise=True), dataset,
                num_boost_round=chosen.get('lgb', 3500), valid_sets=valid,
                callbacks=[lgb.early_stopping(150, verbose=False)] if stage == 'probe' else [])
            lgb_eval = expit(lgb_model.predict(evaluation, raw_score=True) + margins_eval).astype('float32')
            lgb_test = expit(lgb_model.predict(test_frame, raw_score=True) + glm_test).astype('float32') if stage == 'refit' else None
            if stage == 'probe':
                chosen['lgb'] = int(lgb_model.best_iteration)
            del lgb_model, dataset, valid
            gc.collect()
            xgb_model = XGBClassifier(max_depth=2, min_child_weight=80, reg_lambda=30, learning_rate=.045,
                subsample=.85, colsample_bytree=1., tree_method='hist', device='cuda', enable_categorical=True,
                eval_metric='auc', random_state=MODEL_SEED, n_jobs=2, n_estimators=chosen.get('xgb', 2200),
                **({'early_stopping_rounds': 120} if stage == 'probe' else {}))
            xgb_model.fit(fit, y[fit_ids], base_margin=margins_fit, verbose=False,
                **({'eval_set': [(evaluation, y[eval_ids])], 'base_margin_eval_set': [margins_eval]} if stage == 'probe' else {}))
            assert json.loads(xgb_model.get_booster().save_config())['learner']['generic_param']['device'].startswith('cuda')
            xgb_eval = xgb_model.predict_proba(evaluation, base_margin=margins_eval)[:, 1]
            xgb_test = xgb_model.predict_proba(test_frame, base_margin=glm_test)[:, 1] if stage == 'refit' else None
            if stage == 'probe':
                chosen['xgb'] = int(xgb_model.best_iteration) + 1
                inner_auc = {n: float(roc_auc_score(y[eval_ids], p)) for n, p in zip(names, [lgb_eval, elastic_eval, xgb_eval])}
            else:
                for name, vp, tp in zip(names, [lgb_eval, elastic_eval, xgb_eval], [lgb_test, elastic_test, xgb_test]):
                    assert np.isfinite(vp).all() and np.isfinite(tp).all()
                    predictions[f'{name}_foldval_f{f}'] = np.asarray(vp, dtype='float32')
                    predictions[f'{name}_foldtest_f{f}'] = np.asarray(tp, dtype='float32')
            count = fit.shape[1]
            del fit, evaluation, test_frame, extra, xgb_model
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
        progress[str(f)] = dict(rounds=chosen, inner_auc=inner_auc, features=count, seconds=time.monotonic() - fold_started)
        persist()
        print('C1_FOLD_COMPLETE', f, json.dumps(progress[str(f)]), flush=True)
    for name in names:
        oof = np.full(len(y), np.nan, dtype='float32')
        for f, (_, va) in enumerate(folds):
            oof[va] = predictions[f'{name}_foldval_f{f}']
        predictions[name + '_oof'] = oof
        predictions[name + '_test'] = np.mean([predictions[f'{name}_foldtest_f{f}'] for f in range(5)], axis=0).astype('float32')
        records.append(dict(run_id=name, status='complete', hypothesis='C1 shared cumulative bank; ' + name,
            config=json.dumps(summary['c1_configs']), split_seed=SPLIT_SEED, encoding_seed=ENCODING_SEED,
            model_seed=MODEL_SEED, cv='stratified-5fold-inner-stopping-refit', oof_auc=float(roc_auc_score(y, oof)),
            fold_auc=json.dumps([float(roc_auc_score(y[va], oof[va])) for _, va in folds]),
            fingerprints=json.dumps(fingerprints), versions=json.dumps(versions), execution='Kaggle GPU',
            feature_counts=json.dumps([progress[str(f)]['features'] for f in range(5)])))
    persist()


persist()
if ROUND == 11:
    try:
        run_c1_batch()
    except Exception as error:
        summary.update(status='partial', error=repr(error))
        persist()
        raise
    configs = [{'name': r['run_id']} for r in records if r['status'] == 'complete']
for config in ([] if ROUND == 11 else configs):
    try:
        run(config)
    except TimeoutError:
        summary['budget_exhausted'] = True
        break

completed = [r for r in records if r['status'] == 'complete']
assert completed, 'No complete five-fold models'
summary['pairwise_prediction_correlations'] = {
    a['run_id'] + '|' + b['run_id']: float(np.corrcoef(predictions[a['run_id'] + '_oof'], predictions[b['run_id'] + '_oof'])[0, 1])
    for a, b in combinations(completed, 2)}
# Fixed equal weights, specified before examining labels; no learned meta-model score inflation.
if len(completed) == len(configs) and len(completed) > 1:
    name = PREFIX + 'fixed_blend'
    for suffix in ['_oof', '_test']:
        predictions[name + suffix] = np.mean([predictions[r['run_id'] + suffix] for r in completed], axis=0).astype('float32')
    scores = [float(roc_auc_score(y[va], predictions[name + '_oof'][va])) for _, va in folds]
    records.append(dict(run_id=name, status='complete', hypothesis='Predeclared equal blend of all complete cumulative-feature model recipes',
                        oof_auc=float(roc_auc_score(y, predictions[name + '_oof'])), fold_auc=json.dumps(scores),
                        cv='stratified-5fold-fixed-weights', prediction_keys=name + '_oof,' + name + '_test'))
best = max([r for r in records if r['status'] == 'complete'], key=lambda r: r['oof_auc'])
summary['selected_individual'] = best['run_id']
summary['selection_rule'] = 'Select model/blend by OOF for candidate preparation; score is selection evidence, not an untouched final estimate. Retain all features.'

def submission(label, run_id):
    probability = predictions[run_id + '_test']
    assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
    output = sample.copy()
    output['is_fraud'] = probability
    filename = 'submission_' + label + '.csv'
    output.to_csv(OUT / filename, index=False, float_format='%.10f')
    loaded = pd.read_csv(OUT / filename)
    assert loaded.columns.tolist() == sample.columns.tolist() and np.array_equal(loaded.id, sample.id)
    assert loaded.id.is_unique and loaded.is_fraud.between(0, 1).all()
    score = next(r['oof_auc'] for r in records if r['run_id'] == run_id)
    return {'model': run_id, 'filename': filename, 'oof_auc': score}

candidates = [submission('best', best['run_id'])]
summary['failed_models'] = [r for r in records if r['status'] != 'complete']
summary['candidates'] = candidates
summary['training_seconds'] = time.monotonic() - START
summary['status'] = 'complete' if len(completed) == len(configs) else 'partial'
persist()
(OUT / 'candidates.json').write_text(json.dumps(candidates, indent=2))
signal.alarm(0)
print('ROUND_COMPLETE', json.dumps(summary), flush=True)
