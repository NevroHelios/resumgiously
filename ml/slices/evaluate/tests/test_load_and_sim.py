import json

import numpy as np
import polars as pl

from ml.core import contracts as C
from ml.slices.evaluate import load_test as LT
from ml.slices.evaluate import mock_matcher as MM
from ml.slices.evaluate.simulate import feedback_update, recovery, simulate


def _users(n=3000, seed=0):
    r = np.random.default_rng(seed)
    return pl.DataFrame({
        "user_id": np.arange(n, dtype=np.uint32), "stage": r.choice(C.STAGES, n), "engineering": r.random(n) < .5,
        "country": r.choice(["IN", "US", "CA", "DE", "RU"], n), "level": r.integers(0, 7, n).astype(np.int8),
        "arch1": r.integers(0, 10, n).astype(np.uint16), "remote_only": r.random(n) < .1,
        "level_lo": np.full(n, -1, np.int8), "level_hi": np.full(n, 1, np.int8)})


def test_group_keys_and_region():
    u = _users()
    s = {k: LT.group_stats(u, k)["groups"] for k in LT.STAT_KEYS}
    assert s["arch1|level"] <= 70 and s["arch1|level"] < s["arch1|level|region"] < s["arch1|level|country"]
    reg = u.head(5).select(LT.key_expr("country|region"))["gk"].to_list()
    assert all(g.split("|")[1] == {"IN": "IN", "US": "NA", "CA": "NA"}.get(g.split("|")[0], "ROW") for g in reg)


def test_mock_matcher_contract_and_filters():
    MM._STATE.clear()
    MM.setup({"n_jobs": 5000, "country_share": {"IN": .5, "US": .5}})
    u = _users(500)
    out = MM.match_group("3|2", u)
    C.validate(out, "matches")
    assert out.group_by("user_id").len()["len"].max() <= 3
    assert out["rank"].min() == 1
    MM._STATE.clear()


def test_time_groups_and_projection_saturates():
    u = _users()
    t = LT.time_groups(u, "arch1|level", "ml.slices.evaluate.mock_matcher:sleep_match_group", workers=4,
                       executor="thread", sample=20, context={})
    assert t["groups_timed"] == 20 and t["groups_total"] == LT.group_stats(u, "arch1|level")["groups"]
    assert t["seconds_per_group"]["p50"] > 0.004
    shares = u.group_by(LT.key_expr("arch1|level")).len()["len"].to_numpy() / u.height
    proj = {(p["users"], p["model"]): p for p in LT.project(t, shares, 0.04, 64)}
    assert proj[(10**9, "A_1_group_per_1000")]["groups"] == 10**6
    assert proj[(10**9, "B_this_key")]["groups"] == len(shares)  # bounded key saturates


def test_load_test_cli_writes_json_and_md(tmp_path):
    p = tmp_path / "users.parquet"
    _users(2000).write_parquet(p)
    LT.main(["--users", str(p), "--matcher", "ml.slices.evaluate.mock_matcher:sleep_match_group", "--workers", "2",
             "--out-dir", str(tmp_path), "--time-keys", "arch1|level|region"])
    rep = json.loads((tmp_path / "load_test.json").read_text())
    assert [t["key"] for t in rep["timing"]] == ["arch1|level", "arch1|level|region"]
    assert len(rep["projections"]) == 8 and (tmp_path / "load_test.md").exists()


def test_feedback_recovers_hidden_preference_better_than_none():
    fb = recovery(*simulate(users=60, days=25, seed=1, feedback=True))
    nofb = recovery(*simulate(users=60, days=25, seed=1, feedback=False))
    assert fb["hidden_arch_top1"] > max(0.3, 2 * nofb["hidden_arch_top1"])
    assert fb["other_company_blocked"] == 0.0


def test_company_rejection_does_not_move_user_mix():
    m = np.array([.5, .3, .2])
    assert np.allclose(feedback_update(m, [], []), m)  # company-only day: nothing liked or role-rejected
