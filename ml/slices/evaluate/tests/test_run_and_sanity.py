import json
import math

import polars as pl
import pytest

from ml.core import contracts as C
from ml.slices.evaluate import run as R
from ml.slices.evaluate import sanity as S
from ml.slices.evaluate.metrics import recall_at


def _labels():
    return pl.DataFrame({"user_id": ["real:x"] * 4, "uid": ["A", "B", "C", "D"], "grade": [3, 2, 1, 1],
                         "band": [1] * 4, "company": ["a", "b", "c", "d"]},
                        schema_overrides={"grade": pl.Int8, "band": pl.Int8})


def _matches(user="real:x", uids=("A", "X", "C")):
    n = len(uids)
    return pl.DataFrame({"user_id": [user] * n, "date": [C.DAY] * n, "rank": list(range(1, n + 1)), "uid": list(uids),
                         "score": [1.0] * n, "reasons": [""] * n},
                        schema_overrides={"rank": pl.Int8, "score": pl.Float32})


def test_recall_at_counts_runners_up_and_cuts_at_k():
    ranked = pl.DataFrame({"user_id": ["real:x"] * 5, "rank": [1, 2, 3, 4, 5], "uid": ["A", "X", "C", "Y", "D"]})
    r = recall_at(ranked, _labels(), ks=(2, 5)).row(0, named=True)
    assert r["n_relevant"] == 4 and r["recall@2"] == pytest.approx(1 / 4) and r["recall@5"] == pytest.approx(3 / 4)
    r2 = recall_at(ranked, _labels(), ks=(5,), min_grade=2).row(0, named=True)
    assert r2["n_relevant"] == 2 and r2["recall@5"] == pytest.approx(1 / 2)


def test_gold_section_with_candidates():
    cands = pl.DataFrame({"group_key": ["u:real:x|L1"] * 4 + ["a3|L1"] * 2, "uid": ["X", "A", "D", "C", "A", "B"],
                          "bm25": [1.0] * 6, "ann": [0.0] * 6, "rrf": [1.0] * 6, "rank": [1, 2, 3, 4, 1, 2]})
    g = R.gold_section(_matches(), cands.lazy(), _labels())["real:x"]
    idcg10 = 7 + 3 / math.log2(3) + 1 / 2 + 1 / math.log2(5)
    assert g["ndcg@10"] == pytest.approx((7 + 1 / 2) / idcg10)
    assert g["picks_recall@10_g1"] == pytest.approx(2 / 4) and g["judged@3"] == pytest.approx(2 / 3)
    assert g["candidates_group"] == "u:real:x|L1" and g["cand_recall@10_g1"] == pytest.approx(3 / 4)
    by_uid = {r["uid"]: r for r in g["gold"]}
    assert by_uid["A"]["pick_rank"] == 1 and by_uid["A"]["candidate_pos"] == 2 and by_uid["B"]["candidate_pos"] is None


def test_gold_section_user_missing_from_matches():
    g = R.gold_section(_matches(user="syn:1"), None, _labels())["real:x"]
    assert g["in_matches"] is False and "ndcg@10" not in g


def test_location_status_rules():
    df = pl.DataFrame({"uc": ["IN", "IN", "IN", "IN", "IN", "IN"], "ro": [False, True, False, False, False, False],
                       "mode": ["remote_global", "hybrid", "onsite", "onsite", "remote_region", "unknown"],
                       "c": [[], ["IN"], ["IN"], ["US"], [], []]})
    st = df.select(S.location_status(pl.col("uc"), pl.col("ro"), pl.col("mode"), pl.col("c")).alias("s"))["s"].to_list()
    assert st == ["ok", "violation", "ok", "violation", "unknown", "unknown"]


def test_level_from_title():
    t = pl.DataFrame({"title": ["ML Intern", "Senior Engineer", "Staff SWE", "Engineering Manager", "Engineer",
                                "Head of Data", "Junior Dev"]})
    assert t.select(S.level_from_title_expr())["literal"].to_list() == [0, 3, 4, 5, 2, 6, 1]


def test_sanity_report_by_hand():
    users = pl.DataFrame({"user_id": ["syn:1", "syn:2"], "stage": ["exp_0_2", "exp_5_10"], "engineering": [True, False],
                          "country": ["UK", "US"], "level": [1, 3], "level_lo": [-1, -1], "level_hi": [1, 1],
                          "remote_only": [False, True], "never_companies": [["Evil"], []]},
                         schema_overrides={"level": pl.Int8, "level_lo": pl.Int8, "level_hi": pl.Int8})
    jobs = pl.DataFrame({"uid": ["j1", "j2", "j3", "j4"], "company": ["evil", "Acme", "acme", None],
                         "level": [1, 3, 0, None], "loc_mode": ["onsite", "onsite", "remote_global", "unknown"],
                         "countries": [["GB"], ["DE"], [], []]}, schema_overrides={"level": pl.Int8})
    m = pl.concat([_matches("syn:1", ("j1", "j2", "j3")), _matches("syn:2", ("j2", "j4"))])
    rep = {r["persona"]: r for r in S.report(m, users, jobs, k=3).to_dicts()}
    u1, all_ = rep["exp_0_2|eng"], rep["ALL"]
    assert u1["n_users"] == 1 and u1["share_full@3"] == 1.0 and u1["users_dup_company"] == 1.0
    assert u1["gap_0"] == pytest.approx(1 / 3) and u1["gap_>=+2"] == pytest.approx(1 / 3)
    assert u1["outside_window"] == pytest.approx(1 / 3)       # j2: gap +2
    assert u1["loc_violation"] == pytest.approx(1 / 3)        # j2 in DE; UK user matches GB via alias
    assert u1["never_company"] == pytest.approx(1 / 3)        # "evil" vs never list "Evil"
    assert rep["exp_5_10|non_eng"]["loc_violation"] == pytest.approx(1 / 2)  # remote_only user, onsite job
    assert all_["n_users"] == 2 and all_["share_full@3"] == 0.5 and all_["n_picks"] == 5
    assert all_["gap_unknown"] == pytest.approx(1 / 5)


def test_run_cli_missing_matches_exits_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert R.main(["--dev"]) == 0
    assert "matches table not found" in capsys.readouterr().out
    assert not (tmp_path / "ml").exists()


def test_run_cli_end_to_end(tmp_path, monkeypatch):
    golden = tmp_path / "g.json"
    golden.write_text(json.dumps({"user_id": "real:x", "top10": [{"uid": "A", "grade": 3}],
                                  "runners_up": [{"uid": "C", "grade": 1}]}))
    monkeypatch.chdir(tmp_path)
    C.write(_matches(), "matches", dev=True)
    prof = pl.DataFrame({"user_id": ["real:x"], "stage": ["year_3_4"], "engineering": [True], "country": ["IN"],
                         "level": [1], "skill_ids": [[]], "skill_w": [[]], "arch_ids": [[]], "arch_w": [[]],
                         "target_text": [""], "query_text": [""], "remote_only": [False], "min_pay_pctile": [None],
                         "hide_unpaid_trial": [False], "hide_no_salary": [False], "level_lo": [-1], "level_hi": [1],
                         "never_companies": [[]]})
    C.write(prof, "user_profiles", dev=True)
    assert R.main(["--dev", "--golden", str(golden), "--out-dir", "out"]) == 0
    rep = json.loads((tmp_path / "out" / f"eval_{C.DAY}_dev.json").read_text())
    assert rep["gold"]["real:x"]["picks_recall@10_g1"] == 1.0 and rep["candidates_path"] is None
    assert rep["persona"]["table"][-1]["persona"] == "ALL" and rep["persona"]["users_evaluated"] == 1
    assert (tmp_path / "out" / f"eval_{C.DAY}_dev.md").exists()


def test_gold_summary_macro_tune_vs_held_out():
    from ml.slices.evaluate.run import gold_summary
    gold = {"a": {"ndcg@10": 0.5, "ndcg@3": 0.2, "judged@10": 1.0}, "b": {"ndcg@10": 0.3},
            "h": {"ndcg@10": 0.9, "ndcg@3": 1.0, "judged@10": 1.0}}
    s = gold_summary(gold, held_out={"h"})
    assert s["tune"]["users"] == 2 and s["tune"]["ndcg@10"] == pytest.approx(0.4)
    assert s["tune"]["ndcg@3"] == pytest.approx(0.1)            # a user without picks counts as 0
    assert s["held_out"]["users"] == 1 and s["held_out"]["ndcg@10"] == pytest.approx(0.9)
