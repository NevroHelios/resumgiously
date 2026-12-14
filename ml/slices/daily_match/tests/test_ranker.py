"""C11 ranker: one feature function for serving and training, linear == day-0, lgbm switch + fallbacks."""
import json

import numpy as np
import polars as pl
import pytest

from ml.slices.daily_match import profiles as P, ranker as R, train as T
from ml.slices.daily_match.config import CFG
from ml.slices.daily_match.tests.test_daily_match import _arch_fixture


def _full(m, u):
    _, rows, fulls, _ = m.match_group(P.group_key(u), [u], keep_all_for={u["user_id"]})
    return rows, fulls[u["user_id"]]


def test_features_complete_and_linear_is_day0(tmp_path, monkeypatch):
    m, u, _ = _arch_fixture(tmp_path, monkeypatch)
    _, full = _full(m, u)
    assert set(R.FEATURES) <= set(full.columns) and full.height > 0
    w = CFG["weights"]
    lin = sum(w[k] * np.nan_to_num(full[c].to_numpy(), nan=0.0) for k, c in R.LINEAR_KEYS.items())
    assert np.allclose(full["day0"].to_numpy(), lin, atol=1e-5)
    assert np.allclose(full["score"].to_numpy(), full["day0"].to_numpy())          # default scorer = linear
    assert full["ann_cos"].is_nan().all() and full["ann_rank"].is_nan().all()      # no embeddings: NaN, no failure
    assert (full["filler"].to_numpy() == 0.0).all()                                 # read from job_archetypes
    assert ((full["level_gap"] >= -4) & (full["level_gap"] <= 4)).all()


def _tiny_model(tmp_path, features, offset=0.0):
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    X = rng.random((200, len(features))).astype(np.float32)
    y = (X[:, 0] * 3.99).astype(int)
    b = lgb.train(dict(objective="lambdarank", verbose=-1, min_data_in_leaf=5, num_threads=1),
                  lgb.Dataset(X, y, group=[20] * 10, feature_name=features), num_boost_round=5)
    p = str(tmp_path / "lgbm_test.txt")
    b.save_model(p)
    json.dump({"features": features, "day0_offset": offset}, open(p.replace(".txt", ".meta.json"), "w"))
    return p, b


def test_lgbm_scorer_in_the_matcher(tmp_path, monkeypatch):
    m, u, _ = _arch_fixture(tmp_path, monkeypatch)
    p, b = _tiny_model(tmp_path, R.FEATURES, offset=2.0)
    monkeypatch.setitem(CFG, "ranker", "lgbm")
    monkeypatch.setitem(CFG, "ranker_model", p)
    m.score_fn = R.scorer(m.day)
    rows, full = _full(m, u)
    X = full.select(R.FEATURES).to_numpy().astype(np.float32)
    assert np.allclose(full["score"].to_numpy(), b.predict(X) + 2.0 * X[:, 0], atol=1e-4)
    assert rows and len({r["uid"] for r in rows}) == len(rows)


def test_lgbm_falls_back_to_linear(tmp_path, monkeypatch):
    p, _ = _tiny_model(tmp_path, ["a", "b"])                 # trained on other features
    monkeypatch.setitem(CFG, "ranker", "lgbm")
    for path in (p, str(tmp_path / "missing.txt")):
        monkeypatch.setitem(CFG, "ranker_model", path)
        with pytest.warns(UserWarning):
            assert R.scorer("x") is R.linear_score


def test_held_out_never_trained_on():
    from ml.slices.evaluate.run import HELD_OUT
    assert T.HELD_OUT == HELD_OUT
    lab = T.hand_labels()
    assert lab.height and not lab["user_id"].is_in(list(HELD_OUT)).any()


def test_ndcg10_and_rank_log():
    labels = {"a": 3, "b": 1, "z": 2}                         # z is not in the list: ideal still counts it
    assert T.ndcg10(np.array([2.0, 1.0, 0.0]), ["a", "z", "b"], labels) == pytest.approx(1.0)
    assert T.ndcg10(np.array([0.0, 1.0]), ["a", "b"], labels) < T.ndcg10(np.array([1.0, 0.0]), ["a", "b"], labels)
    r = R._rank_log(np.array([0.1, 0.9, 0.5]), np.array([True, True, False]))
    assert r[1] == 1.0 and r[0] == pytest.approx(np.log2(3)) and np.isnan(r[2])
