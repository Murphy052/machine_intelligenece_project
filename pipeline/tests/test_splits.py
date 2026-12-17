from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.splits import KEY, grouped_run_split, leave_config_out, leave_one_server_out

RT = Path(__file__).resolve().parents[1] / "data" / "run_table.parquet"
CLASSES = {"cpu", "memory", "disk"}


@pytest.fixture(scope="module")
def keys():
    if not RT.exists():
        pytest.skip("data/run_table.parquet missing; run src/preprocess.py first")
    return pd.read_parquet(RT)[KEY + ["class"]]


SPLITS = {
    "leave_one_server_out": lambda k: list(leave_one_server_out(k)),
    "leave_config_out": lambda k: list(leave_config_out(k)),
    "leave_one_config_out": lambda k: list(leave_config_out(k, n_splits=None)),
    "grouped_run_split": lambda k: list(grouped_run_split(k)),
}


def _keyset(k, idx):
    return set(map(tuple, k.iloc[idx][KEY].to_numpy()))


@pytest.mark.parametrize("name", SPLITS)
def test_no_run_key_overlap_and_all_classes_in_train(keys, name):
    folds = SPLITS[name](keys)
    assert folds
    for tr, te in folds:
        assert len(tr) and len(te)
        assert len(np.intersect1d(tr, te)) == 0
        assert not (_keyset(keys, tr) & _keyset(keys, te))
        assert set(keys["class"].iloc[tr]) == CLASSES


@pytest.mark.parametrize("name", SPLITS)
def test_folds_cover_every_row_at_most_once_in_test(keys, name):
    te_all = np.concatenate([te for _, te in SPLITS[name](keys)])
    if name != "grouped_run_split":  # CV-style splits: each row tested exactly once
        assert len(te_all) == len(keys) and len(np.unique(te_all)) == len(keys)


def test_leave_one_server_out_no_infra_overlap(keys):
    folds = SPLITS["leave_one_server_out"](keys)
    assert len(folds) == 5
    for tr, te in folds:
        assert not set(keys.infra.iloc[tr]) & set(keys.infra.iloc[te])
        assert keys.infra.iloc[te].nunique() == 1


@pytest.mark.parametrize("name", ["leave_config_out", "leave_one_config_out"])
def test_leave_config_out_no_config_overlap(keys, name):
    for tr, te in SPLITS[name](keys):
        assert not set(keys.config.iloc[tr]) & set(keys.config.iloc[te])


def test_leave_config_out_stratified(keys):
    # 20 cpu / 5 memory / 10 disk configs over 5 folds -> 4 / 1 / 2 configs per test fold
    for _, te in leave_config_out(keys):
        per_cls = keys.iloc[te].drop_duplicates("config")["class"].value_counts().to_dict()
        assert per_cls == {"cpu": 4, "memory": 1, "disk": 2}


def test_splits_deterministic(keys):
    a = [te.tolist() for _, te in leave_config_out(keys, seed=0)]
    b = [te.tolist() for _, te in leave_config_out(keys, seed=0)]
    assert a == b
