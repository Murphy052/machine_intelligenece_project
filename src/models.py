"""Baseline model definitions + the server-normalization pipeline step.

Every model is a Pipeline whose FIRST step is ServerNorm. It receives X with the 30 feature columns
plus an 'infra' column (metadata, used only to choose normalization statistics; it is dropped and never
reaches the model). mode="none" just drops 'infra'; mode="per_server" applies PerServerScaler fit on
the rows passed to fit(), i.e. on TRAIN only (inside inner CV, on the inner-train part only).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import FEATURE_COLS
from src.normalization import PerServerScaler

SEED = 0


class ServerNorm(BaseEstimator, TransformerMixin):
    """mode:
      "none"       - no normalization.
      "per_server" - (v1 "B") per-server stats fit on TRAIN servers; an unseen server gets pooled
                     train stats (unseen="global").
      "self"       - (v2 "C", TRANSDUCTIVE) every server is standardized with its OWN unlabeled feature
                     statistics. Train servers: stats from their train rows (in fit). A server not seen
                     in fit: stats from the rows of that server in the batch passed to transform(),
                     i.e. it REQUIRES A BATCH of unlabeled rows from the new server. No labels are used.
                     calibrate(X) stores such stats explicitly (used for single-sample timing).
    exclude: feature columns to drop (diagnostics only; default none).
    """

    def __init__(self, mode="none", exclude=()):
        self.mode = mode
        self.exclude = exclude

    def _cols(self):
        return [c for c in FEATURE_COLS if c not in set(self.exclude)]

    def fit(self, X, y=None):
        if self.mode in ("per_server", "self"):
            unseen = "global" if self.mode == "per_server" else "self"
            self.scaler_ = PerServerScaler(method="standard", unseen=unseen).fit(X[self._cols()], X["infra"])
        self.fitted_ = True  # lets sklearn's check_is_fitted pass in mode="none"
        return self

    def calibrate(self, X):
        """Store own-batch stats for servers in X that were not seen in fit (mode="self" only)."""
        assert self.mode == "self"
        for s in X["infra"].unique():
            if s not in self.scaler_.stats_:
                self.scaler_.stats_[s] = self.scaler_._stats(X.loc[X["infra"] == s, self._cols()])
        return self

    def transform(self, X):
        if self.mode in ("per_server", "self"):
            return self.scaler_.transform(X[self._cols()], X["infra"]).to_numpy()
        return X[self._cols()].to_numpy(dtype=float)


def make_models(norm_mode: str, exclude=()):
    """name -> (pipeline, param_grid). Grids are small and fixed."""
    sn = lambda: ("norm", ServerNorm(norm_mode, exclude))
    return {
        "majority": (Pipeline([sn(), ("clf", DummyClassifier(strategy="most_frequent"))]), {}),
        "logreg": (
            Pipeline([sn(), ("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000, random_state=SEED))]),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "tree": (
            Pipeline([sn(), ("clf", DecisionTreeClassifier(random_state=SEED))]),
            {"clf__max_depth": [3, 5, 10, None], "clf__min_samples_leaf": [1, 5]},
        ),
        "forest": (
            Pipeline([sn(), ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1))]),
            {"clf__max_depth": [None, 10], "clf__max_features": ["sqrt", 0.5]},
        ),
        "mlp": (
            Pipeline([sn(), ("scale", StandardScaler()),
                      ("clf", MLPClassifier(max_iter=2000, random_state=SEED))]),
            {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]},
        ),
    }


def param_count(clf):
    if isinstance(clf, LogisticRegression):
        return int(clf.coef_.size + clf.intercept_.size)
    if isinstance(clf, MLPClassifier):
        return int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_))
    return np.nan


def node_count(clf):
    if isinstance(clf, DecisionTreeClassifier):
        return int(clf.tree_.node_count)
    if isinstance(clf, RandomForestClassifier):
        return int(sum(e.tree_.node_count for e in clf.estimators_))
    return np.nan
