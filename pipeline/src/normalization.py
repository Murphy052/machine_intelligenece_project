"""Per-server feature normalization. NOT applied by default anywhere in the pipeline.

Why: several features scale with the server, not the workload. cpu_* depends on core count (a 1-thread
stress-ng job is ~0.8% cpu_mean on 128-thread Infra-B but ~25% on 4-thread Infra-E); memory_util_gb on
installed RAM (8 GiB to 512 GiB); energy on the platform's power envelope. See PIPELINE_REPORT.md.

Leakage rule: statistics are fit on TRAIN rows only (per training server), never on test rows.

How to handle a held-out server (leave_one_server_out), where no training rows from that server exist.
The `unseen` argument makes this an explicit choice:
  * "error"  (default): refuse. Forces the caller to choose.
  * "global": use statistics pooled over all TRAIN servers. No test information is used, but the
              held-out server is NOT normalized relative to itself, so per-server scale shifts stay.
  * "self"  : transductive calibration. Fit the held-out server's statistics on its own TEST FEATURE
              rows (never its labels). This is legitimate only if deployment really provides an
              unlabeled calibration batch from the new machine. Caveat: those statistics depend on the
              test server's class mix (e.g. Infra-D has very few disk runs), so they leak the label
              distribution indirectly. Report results with and without it, and never fit "self" on the
              same rows the score is computed on without saying so.
A metadata-based alternative that needs no test data: divide CPU features by known hardware specs (core
count, RAM size) from the infrastructure table. This uses hardware specs, not measurements.
"""
import numpy as np
import pandas as pd


class PerServerScaler:
    def __init__(self, method: str = "standard", unseen: str = "error", eps: float = 1e-12):
        assert method in ("standard", "robust") and unseen in ("error", "global", "self")
        self.method, self.unseen, self.eps = method, unseen, eps

    def _stats(self, X: pd.DataFrame):
        if self.method == "standard":
            return X.mean(), X.std(ddof=0)
        return X.median(), X.quantile(0.75) - X.quantile(0.25)

    def fit(self, X: pd.DataFrame, servers):
        servers = np.asarray(servers)
        self.stats_ = {s: self._stats(X[servers == s]) for s in np.unique(servers)}
        self.global_ = self._stats(X)
        return self

    def transform(self, X: pd.DataFrame, servers) -> pd.DataFrame:
        servers = np.asarray(servers)
        out = X.copy().astype(float)
        for s in np.unique(servers):
            m = servers == s
            if s in self.stats_:
                loc, scale = self.stats_[s]
            elif self.unseen == "global":
                loc, scale = self.global_
            elif self.unseen == "self":
                loc, scale = self._stats(X[m])  # transductive: test FEATURES only, see module docstring
            else:
                raise KeyError(f"server {s!r} not seen in fit(); choose unseen='global' or 'self'")
            out.loc[m] = (X[m] - loc) / (scale + self.eps)
        return out
