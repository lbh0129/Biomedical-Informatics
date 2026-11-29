"""Leakage-safe block preprocessing with LR/XGBoost; no deep-learning dependency."""
from itertools import product
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


class OmicsPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, block_sizes, view_names, k=100, max_missing=.20, min_mutation_count=3):
        self.block_sizes = block_sizes
        self.view_names = view_names
        self.k = k
        self.max_missing = max_missing
        self.min_mutation_count = min_mutation_count

    def fit(self, X, y):
        self.blocks_ = []
        start = 0
        if len(self.block_sizes) != len(self.view_names):
            raise ValueError("View names and block sizes differ")
        for size, view in zip(self.block_sizes, self.view_names):
            x = X[:, start:start + size]
            keep = np.isnan(x).mean(axis=0) <= self.max_missing
            if view == "mutation":
                keep &= (x == 1).sum(axis=0) >= self.min_mutation_count
                keep &= (x == 0).sum(axis=0) >= self.min_mutation_count
            if not keep.any():
                raise ValueError(f"No eligible train features for {view}")
            imputer = SimpleImputer(strategy="median").fit(x[:, keep])
            variance = VarianceThreshold(0).fit(imputer.transform(x[:, keep]))
            clean = variance.transform(imputer.transform(x[:, keep]))
            selector = SelectKBest(f_classif, k=min(self.k, clean.shape[1])).fit(clean, y)
            scaler = StandardScaler().fit(selector.transform(clean))
            indices = np.flatnonzero(keep)[np.flatnonzero(variance.get_support())[selector.get_support()]] + start
            self.blocks_.append((start, size, keep, imputer, variance, selector, scaler, indices))
            start += size
        if start != X.shape[1]:
            raise ValueError("Block sizes do not match features")
        self.n_features_in_ = X.shape[1]
        self.fit_row_count_ = len(X)
        self.selected_indices_ = np.concatenate([b[-1] for b in self.blocks_])
        return self

    def transform(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count mismatch")
        return np.hstack([scaler.transform(selector.transform(variance.transform(imputer.transform(X[:, start:start + size][:, keep]))))
                          for start, size, keep, imputer, variance, selector, scaler, _ in self.blocks_])


def configurations(kind):
    if kind == "lr":
        return [{"k": k, "C": c} for k, c in product((50, 150), (.01, .1, 1.))]
    return [{"k": k, "max_depth": d, "n_estimators": 160} for k, d in product((50, 150), (2, 3, 4))]


def make_model(block_sizes, views, kind, config, seed=2026):
    if kind == "lr":
        classifier = LogisticRegression(C=config["C"], class_weight="balanced", solver="lbfgs", max_iter=2500, tol=1e-5, random_state=seed)
    else:
        classifier = XGBClassifier(objective="binary:logistic", tree_method="hist", n_jobs=4,
                            learning_rate=.05, max_depth=config["max_depth"], n_estimators=config["n_estimators"],
                            subsample=1., colsample_bytree=1., reg_lambda=5., eval_metric="logloss", random_state=seed)
    return Pipeline([("preprocess", OmicsPreprocessor(tuple(block_sizes), tuple(views), config["k"])), ("classifier", classifier)])


def fit_model(model, X, y, kind):
    if kind == "xgb":
        return model.fit(X, y, classifier__sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


def fused_probability(probabilities, weights=None):
    weights = np.asarray(np.ones(len(probabilities)) if weights is None else weights, dtype=float)
    if len(weights) != len(probabilities) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid fusion weights")
    return np.average(np.stack(probabilities), axis=0, weights=weights)
