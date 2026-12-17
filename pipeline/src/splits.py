"""Evaluation splits. Every function takes `keys`, a DataFrame with columns infra, config, run, class
(one row per sample, e.g. from src.features.load_features), and yields (train_idx, test_idx) as
positional numpy index arrays into `keys`.

All splits are grouped by the run key (infra, config, run), so they stay valid if a later stage has
several rows (windows) per run.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

KEY = ["infra", "config", "run"]


def _run_ids(keys: pd.DataFrame) -> np.ndarray:
    return keys[KEY].astype(str).agg("|".join, axis=1).to_numpy()


def leave_one_server_out(keys: pd.DataFrame):
    """One fold per server (5 folds): train on 4 servers, test on the held-out one."""
    infra = keys["infra"].to_numpy()
    for s in sorted(np.unique(infra)):
        yield np.flatnonzero(infra != s), np.flatnonzero(infra == s)


def config_folds(keys: pd.DataFrame, n_splits: int = 5, seed: int = 0) -> dict:
    """Assign each config NAME (pooled over servers) to a fold, stratified by class: configs of each
    class are shuffled and dealt round-robin over folds, so with 20 cpu / 5 memory / 10 disk configs
    and n_splits=5 every test fold holds 4 cpu + 1 memory + 2 disk configs. A class with fewer configs
    than n_splits cannot appear in every test fold ("stratified where possible")."""
    rng = np.random.default_rng(seed)
    cfg_class = keys.drop_duplicates("config").set_index("config")["class"]
    fold_of, offset = {}, 0
    for cls in sorted(cfg_class.unique()):
        cfgs = sorted(cfg_class[cfg_class == cls].index)
        rng.shuffle(cfgs)
        for i, c in enumerate(cfgs):
            fold_of[c] = (i + offset) % n_splits
        offset += len(cfgs)  # rotate start so small classes don't always land in fold 0
    return fold_of


def leave_config_out(keys: pd.DataFrame, n_splits: int = 5, seed: int = 0):
    """Grouped by config name across ALL servers: a held-out config (e.g. cpu-7) is absent from every
    server in training. n_splits=None gives leave-one-config-out (one fold per config)."""
    cfg = keys["config"].to_numpy()
    if n_splits is None:
        for c in sorted(np.unique(cfg)):
            yield np.flatnonzero(cfg != c), np.flatnonzero(cfg == c)
        return
    fold_of = config_folds(keys, n_splits, seed)
    fold = np.array([fold_of[c] for c in cfg])
    for k in range(n_splits):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def grouped_run_split(keys: pd.DataFrame, test_size: float = 0.2, n_repeats: int = 5, seed: int = 0):
    """Random split by run key, stratified by class. OPTIMISTIC UPPER BOUND ONLY: the same configs and
    servers appear on both sides, so near-replicate runs of a config leak its signature."""
    rid = _run_ids(keys)
    uniq, first = np.unique(rid, return_index=True)
    y = keys["class"].to_numpy()[first]
    sss = StratifiedShuffleSplit(n_splits=n_repeats, test_size=test_size, random_state=seed)
    for tr_u, te_u in sss.split(uniq, y):
        te = np.isin(rid, uniq[te_u])
        yield np.flatnonzero(~te), np.flatnonzero(te)
