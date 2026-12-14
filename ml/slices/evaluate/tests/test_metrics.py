import math

import polars as pl
import pytest

from ml.slices.evaluate.ablate import run, variant_name
from ml.slices.evaluate.gold import load_labels, parse_golden
from ml.slices.evaluate.metrics import evaluate, per_list
from ml.slices.evaluate.personas import parse_user_txt, persona_expr


def _labels():
    return pl.DataFrame({"user_id": ["u1"] * 4, "uid": ["A", "B", "C", "D"], "grade": [3, 2, 0, 1],
                         "band": [1, 1, 4, 2]}, schema_overrides={"grade": pl.Int8, "band": pl.Int8})


def _matches():
    return pl.DataFrame({
        "user_id": ["u1"] * 4 + ["u2"] * 2,
        "date": ["2026-12-07"] * 6,
        "rank": [1, 2, 3, 4, 1, 2],
        "uid": ["X", "A", "C", "B", "A", "B"],
        "score": [1.0] * 6, "reasons": [""] * 6,
    }, schema_overrides={"rank": pl.Int8, "score": pl.Float32})


def _info():
    return pl.DataFrame({"uid": ["X", "A", "B", "C", "D"], "company": ["acme", "acme", "beta", "gamma", "d"],
                         "arch": [None] * 5}, schema_overrides={"arch": pl.Int64})


def test_ndcg_precision_by_hand():
    r = per_list(_matches(), _labels(), _info(), k=3).filter(pl.col("user_id") == "u1").row(0, named=True)
    idcg = 7 + 3 / math.log2(3) + 1 / 2
    assert r["ndcg@3_unl0"] == pytest.approx((7 / math.log2(3)) / idcg)
    assert r["ndcg@3_lab"] == pytest.approx((7 + 3 / 2) / idcg)  # condensed list A, C, B
    assert r["p@3_unl0"] == pytest.approx(1 / 3)
    assert r["p@3_lab"] == pytest.approx(2 / 3)
    assert r["judged@3"] == pytest.approx(2 / 3)
    assert r["coverage@3"] == 1.0
    assert r["div_company@3"] == 2  # X and A are both acme
    assert r["div_arch@3"] is None


def test_perfect_ranking_is_one():
    m = pl.DataFrame({"user_id": ["u1"] * 3, "date": ["d"] * 3, "rank": [1, 2, 3], "uid": ["A", "B", "D"],
                      "score": [1.0] * 3, "reasons": [""] * 3})
    r = per_list(m, _labels(), _info(), k=3).row(0, named=True)
    assert r["ndcg@3_unl0"] == pytest.approx(1.0) and r["ndcg@3_lab"] == pytest.approx(1.0)


def test_evaluate_per_persona_and_coverage():
    personas = pl.DataFrame({"user_id": ["u1", "u2"], "stage": ["year_3_4", "exp_5_10"],
                             "engineering": [True, False]}).with_columns(persona_expr())
    res = evaluate(_matches(), _labels(), personas, info=_info(), k=3, universe=pl.Series(["u3"]))
    assert set(res["persona"]) == {"year_3_4|eng", "exp_5_10|non_eng", "unknown", "ALL"}
    all_ = res.filter(pl.col("persona") == "ALL").row(0, named=True)
    assert all_["n_users"] == 3 and all_["n_labeled"] == 1
    assert all_["coverage@3"] == pytest.approx(1 / 3)  # u1 has 4, u2 has 2, u3 none
    assert all_["diversity@3"] == all_["div_company@3"]  # no archetypes -> company fallback


def test_archetype_diversity_used_when_present():
    info = _info().with_columns(pl.Series("arch", [1, 1, 2, 2, 3], dtype=pl.Int64))
    res = evaluate(_matches(), _labels(), None, info=info, k=3)
    u = per_list(_matches(), _labels(), info, k=3).filter(pl.col("user_id") == "u1").row(0, named=True)
    assert u["div_arch@3"] == 2  # X=1, A=1, C=2
    assert res.filter(pl.col("persona") == "ALL")["diversity@3"][0] == res.filter(pl.col("persona") == "ALL")["div_arch@3"][0]


def test_gold_parser_bands_and_user_id():
    doc = {"user": "demo_dash", "top10": [{"uid": "a", "grade": 3}], "runners_up": [{"uid": "b", "grade": 1}],
           "band4": [{"uid": "c", "grade": 0}], "extra": [{"uid": "d", "grade": 2, "band": 2}]}
    df = parse_golden(doc).sort("uid")
    assert df["user_id"].unique().to_list() == ["real:demo"]
    assert df["band"].to_list() == [1, 1, 4, 2]
    with pytest.raises(ValueError):
        parse_golden({"user": "x", "top10": [{"uid": "a", "grade": 5}]})


def test_real_golden_file_loads():
    lab = load_labels("eval/golden")
    demo = lab.filter(pl.col("user_id") == "real:demo")
    assert demo.height == 18 and demo["grade"].is_between(0, 3).all()


def test_user_txt_header():
    p = parse_user_txt("user_id: real:x\nstage: exp_0_2  (note)\ntarget: HR business partner\n\nbody", "f")
    assert p == {"user_id": "real:x", "stage": "exp_0_2", "engineering": False}
    p = parse_user_txt("user_id: real:y\nstage: new_grad\nengineering: yes\n", "f")
    assert p["engineering"] is True


def test_ablation_runner(tmp_path):
    a = _matches()
    b = a.with_columns(pl.col("rank").reverse().over("user_id"))
    pa, pb = str(tmp_path / "matches_bm25_2026-12-07.parquet"), str(tmp_path / "matches_hybrid_2026-12-07.parquet")
    a.write_parquet(pa)
    b.with_columns(latency_ms=pl.lit(12.0)).write_parquet(pb)
    golden = tmp_path / "g.json"
    golden.write_text('{"user_id": "u1", "top10": [{"uid": "A", "grade": 3}, {"uid": "B", "grade": 2}]}')
    df = run([pa, pb], golden=str(golden), synthetic=False)
    assert df["variant"].to_list() == ["bm25", "hybrid"]
    assert df["ms_per_user"].to_list() == [None, 12.0]
    assert variant_name("x/matches_bm25_ann_rrf_2026-12-07.parquet") == "bm25_ann_rrf"
