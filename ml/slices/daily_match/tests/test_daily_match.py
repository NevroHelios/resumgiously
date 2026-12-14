"""daily_match tests. Unit tests run on literals; `test_end_to_end_*` build a 30-job corpus + 4 users in a temp dir (chdir)
and run the real CLI, with and without upstream tables. The golden test runs on the dev sample and is skipped if absent."""
import json
import os
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from ml.core import contracts as C
from ml.slices.daily_match import impressions, jobs as J, profiles as P, reasons as R
from ml.slices.daily_match.config import CFG
from ml.slices.daily_match.match import _diversify

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))


# ---------------------------------------------------------------- jobs.py fallbacks
def test_level_from_title_confidence():
    assert J.level_from_title("Machine Learning Intern") == (0, J.RULE_CONF)
    assert J.level_from_title("Associate AI Engineer")[0] == 1
    assert J.level_from_title("Senior Data Scientist")[0] == 3
    assert J.level_from_title("Associate Director, Sales")[0] == 6
    assert J.level_from_title("GenAI Engineer") == (2, J.PLAIN_CONF)     # seniority not stated: weak guess


def test_location_fallback():
    assert J.location_fallback("Remote, Global", None, "true", None)[0] == "remote_global"
    assert J.location_fallback("India", None, "true", None) == ("remote_region", ["IN"])
    assert J.location_fallback("Pune, MAHĀRĀSHTRA, India", None, "false", None) == ("onsite", ["IN"])
    assert J.location_fallback("Bengaluru - Hybrid", None, None, None) == ("hybrid", ["IN"])
    assert J.location_fallback("Remote", None, "true", None) == ("remote_unspecified", [])
    assert J.location_fallback("Austin, TX", None, None, None) == ("onsite", ["US"])
    assert J.location_fallback(None, None, None, None) == ("unknown", [])


def test_age_days_formats():
    df = pl.DataFrame({"posted": ["2026-12-07T13:32:32Z", "October 16, 2026", "1795511715", "1794337341488", None, "junk"]})
    age = df.select(J.age_days_expr("2026-12-07"))["age_days"].to_list()
    assert age[0] == 0 and age[1] == 52 and age[4] is None and age[5] is None
    assert all(a is not None and a >= 0 for a in age[2:4])


# ---------------------------------------------------------------- profiles.py
def _user(**kw):
    u = {"user_id": "u", "stage": "exp_0_2", "level": 1, "arch_ids": [], "arch_w": [], "target_text": None,
         "query_text": "", "country": "IN", "remote_only": False, "level_lo": -1, "level_hi": 1,
         "skill_ids": [], "skill_w": [], "never_companies": [], "hide_no_salary": False, "hide_unpaid_trial": False}
    u.update(kw)
    return u


def test_group_key_fallbacks():
    assert P.group_key(_user(arch_ids=[5, 9], arch_w=[0.2, 0.8])) == "a9|L1"
    a = P.group_key(_user(target_text="LLM evaluation engineer roles", query_text="x"))
    b = P.group_key(_user(user_id="v", target_text="LLM evaluation engineer roles", query_text="other words"))
    assert a == b and a.startswith("q:") and a.endswith("|L1")       # same target -> same group, shared retrieval
    assert P.group_key(_user()) == "s:exp_0_2|L1"


def test_group_query_single_and_shared():
    u1 = _user(target_text="ml engineer", query_text="python pytorch")
    assert P.group_query([u1]) == ["ml", "engineer", "ml", "engineer", "python", "pytorch"]
    u2 = _user(user_id="2", target_text="ml engineer", query_text="python sql")
    q = P.group_query([u1, u2] + [_user(user_id=str(i), target_text="ml engineer") for i in range(3, 6)])
    assert "ml" in q and "engineer" in q and "pytorch" in q            # 1 of 5 members = 20% share: kept
    assert P.group_query([_user(arch_ids=[3])], None) == []


def test_skill_regex_and_core():
    sn = P.SkillNames.__new__(P.SkillNames)
    sn.names, sn.aliases = {}, {}
    assert sn.regex("fb:reranking").search("we rerank results") and sn.regex("fb:sql").search("sqlite db") is None
    assert sn.name("fb:llm_eval") == "LLM evaluation" and sn.name("fb:vector_db") == "vector databases"
    assert P.core_skills(["a", "b", "c"], [0.3, 0.9, 0.5], 2) == ["b", "c"]


# ---------------------------------------------------------------- reasons / diversity / impressions
def test_reason_templates():
    assert R.skills_reason(["a", "b"], ["a", "b", "c"], str.upper) == "Matches 2 of your 3 core skills (A, B)"
    assert R.level_reason(0, 0.8, 0, 0.6) == "intern role, at your level"
    assert R.level_reason(2, 0.3, 0, 0.6) == "seniority not stated"
    assert R.location_reason("onsite", ["IN"], "Bengaluru, Karnataka, India", "IN", 1.0) == "Bengaluru (IN)"
    assert R.location_reason("remote_global", [], "Remote", "IN", 1.0) == "Remote (global)"
    assert R.age_reason(3.0) == "posted 3d ago" and R.age_reason(float("nan")) is None


def test_diversify_company_cap_and_visa_cap():
    comp = np.array(["a", "a", "b", "a", "c", "d"])
    out, n = _diversify(np.arange(6), comp, 4, 1)
    assert out.tolist()[:4] == [0, 2, 4, 5] and n == 4 and sorted(out.tolist()) == list(range(6))
    out, n = _diversify(np.arange(6), comp, 10, 1)           # only 4 companies: head is 4, repeats follow
    assert n == 4 and out.tolist()[4:] == [1, 3]
    abroad = np.array([True, False, True, False, True, False])
    out, n = _diversify(np.arange(6), np.array(list("abcdef")), 4, 1, abroad, 1)   # at most 1 visa-abroad job
    assert out.tolist()[:4] == [0, 1, 3, 5]


def test_rrf_of_and_query_weights():
    from ml.slices.daily_match.match import _rrf_of
    r = _rrf_of(np.array([0.5, 2.0, 0.0]), 60, positive_only=True)
    assert r[1] == pytest.approx(1 / 61) and r[0] == pytest.approx(1 / 62) and r[2] == 0.0
    r = _rrf_of(np.array([0.1, -np.inf]), 60)
    assert r[1] == 0.0


def test_impressions_append_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = pl.DataFrame({"user_id": ["u", "u"], "date": ["d", "d"], "rank": [1, 2], "uid": ["j1", "j2"],
                      "score": [1.0, 0.5], "reasons": ["", ""]})
    _, n1 = impressions.append(m, dev=True, shown_at=datetime(2026, 12, 8, 7))
    _, n2 = impressions.append(m, dev=True, shown_at=datetime(2026, 12, 8, 9))     # same day re-run: no dupes
    _, n3 = impressions.append(m.head(1), dev=True, shown_at=datetime(2026, 12, 9, 7))
    log = C.read("impressions", dev=True, lazy=False)
    assert (n1, n2, n3) == (2, 0, 1) and log.height == 3 and log.schema == pl.Schema(C.SCHEMAS["impressions"])
    assert log["position"].to_list() == [1, 2, 1] and log["opened_at"].null_count() == 3


# ---------------------------------------------------------------- end to end on a tiny corpus
TITLES = ["LLM Evaluation Engineer", "Machine Learning Intern", "Senior Backend Engineer", "Director of AI",
          "AI Safety Research Intern", "Accountant", "Data Analyst Intern", "Associate AI Engineer"]


def _write_fixture(tmp_path, with_upstream=False):
    rows = []
    for i in range(30):
        t = TITLES[i % len(TITLES)]
        loc = ["Bengaluru, India", "Remote, Global", "Berlin, Germany", "Pune, India", "Remote"][i % 5]
        rows.append({"uid": f"j{i:02d}", "company": f"co{i % 7}", "title": t, "location": loc, "country": None,
                     "remote": "true" if "Remote" in loc else None,
                     "posted": "2026-12-01" if i != 29 else "2024-01-01",        # j29 is stale
                     "salary_min": "1000" if i % 2 else None, "salary_max": None,
                     "extra": b'{"workplace": null}', "restricted": i == 1,          # j01 is JobSpy: never shown
                     "description": f"{t}. We need python, rag, llm evaluation and evals experience. " * (1 + i % 3)})
    os.makedirs(tmp_path / "features" / "dev")
    pl.DataFrame(rows, schema_overrides={"extra": pl.Binary}).write_parquet(tmp_path / C.DEV_CORPUS)
    users = [
        {**_user(user_id="real:demo", level=0, stage="year_3_4", target_text="AI engineer LLM evaluation",
                 query_text="python rag llm evaluation", skill_ids=["fb:python", "fb:rag", "fb:llm_eval"],
                 skill_w=[1.0, 0.9, 0.8])},
        {**_user(user_id="real:remote", level=0, stage="year_3_4", target_text="AI engineer LLM evaluation",
                 remote_only=True, never_companies=["CO1 Inc"])},
        {**_user(user_id="real:pay", level=0, stage="year_3_4", target_text="AI engineer LLM evaluation",
                 hide_no_salary=True)},
        {**_user(user_id="real:de", level=3, stage="exp_5_10", country="DE", target_text="backend engineer")},
    ]
    up = pl.DataFrame([{**u, "engineering": True, "arch_ids": [], "arch_w": [], "min_pay_pctile": None} for u in users])
    C.write(up, "user_profiles", dev=True)
    if with_upstream:
        lv = pl.DataFrame({"uid": [f"j{i:02d}" for i in range(30)], "level": [0] * 30, "level_source": "rule",
                           "domain": "eng", "confidence": 0.9})
        C.write(lv, "job_level", dev=True)
        jl = pl.DataFrame({"uid": ["j02", "j04", "j09"], "mode": ["onsite", "remote_region", "remote_region"],
                           "countries": [["DE"], [], []], "regions": [["EU"], ["EUROPE"], []],
                           "sponsors_visa": [True, None, None], "confidence": [0.9, 0.8, 0.3]})
        C.write(jl, "job_location", dev=True)


def _run(tmp_path, monkeypatch, with_upstream=False):
    monkeypatch.chdir(tmp_path)
    _write_fixture(tmp_path, with_upstream)
    from ml.slices.daily_match import run
    meta = run.main(["--dev", "--top-k", "5"])
    return meta, {t: C.read(t, dev=True, lazy=False) for t in ("candidates", "matches", "impressions")}


def test_end_to_end_contracts_and_filters(tmp_path, monkeypatch):
    monkeypatch.setitem(CFG, "show_restricted", False)               # production setting: JobSpy rows never shown
    meta, t = _run(tmp_path, monkeypatch)
    for name, df in t.items():
        assert df.schema == pl.Schema(C.SCHEMAS[name]), name
    m = t["matches"]
    assert m["uid"].is_in(["j01", "j29"]).sum() == 0                 # restricted + stale never shown
    jobs = pl.read_parquet(C.DEV_CORPUS)
    mj = m.join(jobs, on="uid").sort("user_id", "rank")
    a = mj.filter(pl.col("user_id") == "real:demo")
    assert a.height == 5 and a["rank"].to_list() == [1, 2, 3, 4, 5]
    assert not a["location"].str.contains("Berlin").any()             # IN user: no German onsite jobs
    assert not a["title"].str.contains("Senior|Director").any()       # explicit seniority outside the level band
    assert a["company"].n_unique() == a.height                          # max one job per company in the top k
    assert a["reasons"].str.contains("core skills").all()
    r = mj.filter(pl.col("user_id") == "real:remote")
    assert r["location"].str.contains("Remote").all() and (r["company"] != "co1").all()
    assert mj.filter(pl.col("user_id") == "real:pay")["salary_min"].is_not_null().all()
    assert mj.filter(pl.col("user_id") == "real:de")["location"].str.contains("Berlin|Remote").all()
    assert t["impressions"].height == m.height                         # real users -> all logged
    assert meta["provenance"]["job_level"].startswith("missing") and meta["groups"] == 2
    assert t["candidates"]["group_key"].str.contains("@").any()        # per-country local lists


def test_end_to_end_uses_upstream_tables(tmp_path, monkeypatch):
    meta, t = _run(tmp_path, monkeypatch, with_upstream=True)
    assert meta["provenance"]["job_level"].startswith("used") and meta["provenance"]["job_location"].startswith("used")
    assert t["matches"].filter(pl.col("user_id") == "real:demo").height == 5
    from ml.slices.daily_match.match import Matcher
    m = Matcher(dev=True, verbose=False)
    assert m.base_ok[1]                                                # show_restricted defaults to True (tests)
    demo = P.load_users(True).filter(pl.col("user_id") == "real:demo").to_dicts()[0]
    ix = np.array([2, 7, 3])         # j02 Berlin (visa via job_location), j07 Berlin (no visa), j03 Pune
    keep, loc = m.user_filter(demo, ix)
    assert keep.tolist() == [False, False, True]                      # a student (level 0): no visa-abroad jobs
    keep, loc = m.user_filter({**demo, "open_to_relocate": True}, ix)  # stated relocation opens them, at low fit
    assert keep.tolist() == [True, False, True] and loc[0] == CFG["loc_fit"]["visa"] < CFG["loc_fit"]["in_country"]
    keep, _ = m.user_filter({**demo, "level": 2, "level_lo": -2}, ix)   # round 1: level alone no longer opens it
    assert keep.tolist() == [False, False, True]
    monkeypatch.setitem(CFG, "visa_min_user_level", 2)                  # the old guess, still configurable
    keep, _ = m.user_filter({**demo, "level": 2, "level_lo": -2}, ix)
    assert keep.tolist() == [True, False, True]
    monkeypatch.setitem(CFG, "visa_min_user_level", None)
    # countries_ok opens onsite/hybrid there (j02, j07 Berlin), visa or not, at a fit just below home
    keep, loc = m.user_filter({**demo, "countries_ok": ["DE"]}, ix)
    assert keep.tolist() == [True, True, True] and loc[0] == loc[1] == CFG["countries_ok_fit"]
    # j04 remote, scope EUROPE only; j09 remote with no scope at all (C3 writes remote_region with empty lists)
    ix = np.array([4, 9])
    keep, loc = m.user_filter(demo, ix)
    assert keep.tolist() == [False, False]                     # round 6 default: no-scope remote is US-only
    monkeypatch.setitem(CFG, "remote_unspec", "everywhere")
    keep, loc = m.user_filter(demo, ix)
    assert keep.tolist() == [False, True] and loc[1] == CFG["loc_fit"]["remote_unspecified"]
    de = P.load_users(True).filter(pl.col("user_id") == "real:de").to_dicts()[0]
    keep, loc = m.user_filter({**de, "level_lo": -3}, ix)
    assert keep.tolist() == [True, True] and loc[0] == CFG["loc_fit"]["in_country"]
    monkeypatch.setitem(CFG, "remote_unspec", "us_only")
    keep, loc = m.user_filter({**de, "level_lo": -3}, ix)
    assert keep.tolist() == [True, False]                      # Europe-scoped remote stays, no-scope remote goes
    # job_level says every job is level 0 with confidence 0.9: "Senior Backend Engineer" (j02) passes demo's band
    assert m.level[2] == 0 and m.level_conf[2] == pytest.approx(0.9)


# ---------------------------------------------------------------- golden sanity on the dev sample
@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, C.DEV_CORPUS)), reason="dev sample not built")
def test_golden_recall_dev(monkeypatch):
    """Regression floor on the golden user, with JobSpy rows hidden (the golden set never judged them)."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setitem(CFG, "show_restricted", False)
    from ml.slices.daily_match.match import Matcher
    from ml.slices.daily_match.run import golden_labels
    m = Matcher(dev=True, verbose=False)
    u = P.load_users(True).filter(pl.col("user_id") == "real:demo").to_dicts()[0]
    gk = P.group_key(u)
    m.prepare_queries({gk: [u]})
    _, rows, fulls, _ = m.match_group(gk, [u], keep_all_for=("real:demo",))
    lab = golden_labels(C.DAY)
    rank = dict(zip(fulls["real:demo"]["uid"], fulls["real:demo"]["rank"]))
    assert len(rows) == CFG["top_k"]
    # 12 of 18 since the JD-level signals (2026-12-08): Supabase AI Platform, Founding Evaluation Engineer and two
    # other golden jobs now read as mid/senior from their JD text, which the strict band for a student drops
    assert sum(1 for g in lab if rank.get(g, 10**9) <= 200) >= 12
    assert sum(1 for g in lab if rank.get(g, 10**9) <= 10) >= 3         # 5 of 18 on 2026-12-08


# ---------------------------------------------------------------- streamed BM25 build == bm25s
def test_streamed_bm25_build_matches_bm25s(tmp_path, monkeypatch):
    import bm25s
    from bm25s.tokenization import Tokenized
    from ml.slices.daily_match import index as I
    monkeypatch.chdir(tmp_path)
    _write_fixture(tmp_path)
    cp = pl.read_parquet(C.DEV_CORPUS)                   # one term found in a single doc (for the pruning check)
    cp.with_columns(pl.when(pl.col("uid") == "j00").then(pl.col("description") + " zyxonlyhere")
                    .otherwise(pl.col("description")).alias("description")).write_parquet(C.DEV_CORPUS)
    monkeypatch.setitem(CFG, "index_batch", 7)          # several batches: vocab merge across batches
    monkeypatch.setitem(CFG, "index_workers", 0)
    meta = I.build(dev=True, verbose=False, min_df=1)
    jobs = pl.read_parquet(C.DEV_CORPUS)
    lv, flat, ln, _ = I._tokenize_batch((jobs["title"].to_list(), jobs["description"].to_list(), [None] * jobs.height,
                                         CFG["title_repeat"], CFG["desc_tokens"]))
    off = np.concatenate([[0], np.cumsum(ln)])
    ref = bm25s.BM25()
    ref.index(Tokenized(ids=[flat[off[i]:off[i + 1]].tolist() for i in range(len(ln))],
                        vocab={t: i for i, t in enumerate(lv)}), show_progress=False)
    ix = I.Index(dev=True)
    assert meta["rows"] == 30 and ix.vocab == {t: i for i, t in enumerate(lv)}
    for q in (["llm", "evaluation", "engineer"], ["accountant"], ["python", "rag", "intern", "intern"]):
        ids = [ix.vocab[t] for t in q]
        np.testing.assert_allclose(ix.scores(q), ref.get_scores(ids), rtol=1e-6)
    dm = ix.doc_major.toarray()                          # saved doc-major == transpose of the term-major weights
    sc = ref.scores
    from scipy.sparse import csc_matrix
    ref_dm = csc_matrix((sc["data"], sc["indices"], sc["indptr"]), shape=(30, len(lv))).toarray()
    np.testing.assert_allclose(dm, ref_dm, rtol=1e-6)
    I.build(dev=True, verbose=False, min_df=2)           # pruning: no term seen in a single doc survives
    ix2 = I.Index(dev=True)
    assert "zyxonlyhere" in ix.vocab and "zyxonlyhere" not in ix2.vocab
    assert np.all(np.diff(ix2.bm25.scores["indptr"]) >= 2)


# ---------------------------------------------------------------- already shown + exploration
def test_recent_shown_window(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = pl.DataFrame({"user_id": ["u"] * 3, "date": "d", "rank": [1, 2, 3], "uid": ["old", "recent", "today"],
                      "score": 1.0, "reasons": ""})
    impressions.append(m[0], "2026-10-01", dev=True, shown_at=datetime(2026, 10, 1, 9))     # 67 days before
    impressions.append(m[1], "2026-12-06", dev=True, shown_at=datetime(2026, 12, 6, 9))
    impressions.append(m[2], "2026-12-07", dev=True, shown_at=datetime(2026, 12, 7, 9))     # the match day itself
    got = impressions.recent_shown("2026-12-07", dev=True, days=30)
    assert got["uid"].to_list() == ["recent"]
    assert impressions.recent_shown("2026-12-07", dev=True, days=0).height == 0
    assert set(impressions.recent_shown("2026-12-08", dev=True, days=90)["uid"]) == {"old", "recent", "today"}


def test_explore_sidecar_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = pl.DataFrame({"user_id": ["u", "u"], "date": "d", "rank": [1, 2], "uid": ["a", "b"], "score": 1.0,
                      "reasons": ["", "Something a bit different: x"]})
    t = datetime(2026, 12, 8, 9)
    impressions.append(m, dev=True, shown_at=t)
    ex = pl.DataFrame({"user_id": ["u"], "uid": ["b"], "position": [2], "kind": ["arch"], "arch_id": [7],
                       "level_gap": [0]})
    assert impressions.append_explore(ex, dev=True, shown_at=t) == 1
    assert impressions.append_explore(ex, dev=True, shown_at=t) == 0              # same-day re-run: no dupes
    log = impressions.explore_log(dev=True).sort("position")
    assert log["is_explore"].to_list() == [False, True] and log["arch_id"].to_list() == [None, 7]


def _arch_fixture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_fixture(tmp_path, with_upstream=True)
    uids = [f"j{i:02d}" for i in range(30)]
    arch = [2 if TITLES[i % len(TITLES)] in ("Data Analyst Intern", "Accountant") else 1 for i in range(30)]
    C.write(pl.DataFrame({"uid": uids, "arch_ids": [[a] for a in arch], "arch_w": [[0.9]] * 30, "filler": 0.0}),
            "job_archetypes", dev=True)
    from ml.slices.daily_match.match import Matcher
    monkeypatch.setitem(CFG, "ann", False)
    m = Matcher(dev=True, verbose=False)
    u = P.load_users(True).filter(pl.col("user_id") == "real:demo").to_dicts()[0]
    u.update(arch_ids=[1, 2], arch_w=[0.7, 0.3])
    return m, u, {d for d, a in zip(uids, arch) if a == 2}


def test_exploration_slot(tmp_path, monkeypatch):
    m, u, arch2 = _arch_fixture(tmp_path, monkeypatch)
    monkeypatch.setitem(CFG, "top_k", 3)
    gk = P.group_key(u)
    picks = {}
    for day in ("2026-12-07", "2026-12-08", "2026-12-07"):
        m.set_shown(None, day)
        m.explore_rows.clear()
        _, rows, _, _ = m.match_group(gk, [u])
        assert len(rows) == 3 and len(m.explore_rows) == 1
        ex = m.explore_rows[0]
        r = rows[ex["position"] - 1]
        assert ex["position"] == 3 and r["uid"] == ex["uid"]                  # last slot, marked in both places
        assert r["reasons"].startswith("Something a bit different: from your #2 interest")
        assert ex["kind"] == "arch" and ex["arch_id"] == 2 and ex["uid"] in arch2   # only level 0 jobs: no level source
        assert sum(x["reasons"].startswith("Something") for x in rows) == 1
        picks.setdefault(day, []).append([x["uid"] for x in rows])
    assert picks["2026-12-07"][0] == picks["2026-12-07"][1]                    # seeded by (user, date)
    monkeypatch.setitem(CFG, "explore_slots", 0)
    m.explore_rows.clear()
    _, rows, _, _ = m.match_group(gk, [u])
    assert not m.explore_rows and not any(x["reasons"].startswith("Something") for x in rows)


def test_already_shown_never_repeated(tmp_path, monkeypatch):
    m, u, _ = _arch_fixture(tmp_path, monkeypatch)
    monkeypatch.setitem(CFG, "top_k", 3)
    gk = P.group_key(u)
    _, rows, _, _ = m.match_group(gk, [u])
    first = [r["uid"] for r in rows]
    m.set_shown(pl.DataFrame({"user_id": [u["user_id"]] * 3, "uid": first}), "2026-12-08")
    _, rows2, fulls, _ = m.match_group(gk, [u], keep_all_for=(u["user_id"],))
    assert rows2 and not set(first) & {r["uid"] for r in rows2}
    f = fulls[u["user_id"]]                                    # the profile ranking still holds them, flagged
    assert set(f.filter(pl.col("already_shown"))["uid"]) == set(first) & set(f["uid"])


def test_candidates_storage_caps(tmp_path, monkeypatch):
    monkeypatch.setitem(CFG, "store_local_n", 4)
    monkeypatch.setitem(CFG, "store_personal_n", 5)
    _, t = _run(tmp_path, monkeypatch)
    c = t["candidates"]
    n = c.group_by("group_key").len()
    assert n.filter(pl.col("group_key").str.contains("@"))["len"].max() <= 4
    assert n.filter(pl.col("group_key").str.starts_with("u:"))["len"].max() <= 5
    assert c.schema == pl.Schema(C.SCHEMAS["candidates"])


# ---------------------------------------------------------------- round 1: experience, language, title fit, dedup
def test_title_key_and_dedup():
    assert J.title_key("Research Scientist, Interpretability, DeepMind", "DeepMind") == \
        J.title_key("Senior Research Scientist - Interpretability (m/f/d)", "Google DeepMind")
    assert J.title_key("Data Engineer", "a") != J.title_key("Data Scientist", "a")
    comp = np.array(["deepmind", "googledeepmind", "x", "y"])
    tk = np.array(["interpretability research scientist", "interpretability research scientist", "a", "a"])
    out, n = _diversify(np.arange(4), comp, 4, 0, title_key=tk)
    assert out.tolist()[:n] == [0, 2, 3] and n == 3            # same title, one company inside the other: dropped
    out, n = _diversify(np.arange(4), comp, 4, 0)              # without title keys: unchanged
    assert n == 4


def test_bump_level_by_exp():
    df = pl.DataFrame({"level": [2, 2, 3, 1], "level_conf": [0.3, 0.9, 0.3, 0.3], "level_src": "job_level",
                       "exp_min": [6.0, 6.0, 1.0, None]}, schema_overrides={"level": pl.Int8, "level_conf": pl.Float32,
                                                                          "exp_min": pl.Float32})
    out = J.bump_level_by_exp(df)
    assert out["level"].to_list() == [3, 2, 3, 1]              # unsure + 6 yrs -> senior; sure / downward / null kept
    assert out["level_conf"][0] == pytest.approx(CFG["exp_level_conf"]) and out["level_src"][0] == "job_level+exp"


def test_role_phrases_and_profile_fallbacks():
    ph = P.role_phrases(_user(target_text="QA automation engineer / SDET roles (Java, Playwright); Berlin or remote "
                                          "Germany"))
    assert (["qa", "automation", "engineer"], 1.0) in ph and (["sdet"], 1.0) in ph       # QA is not Qatar
    assert (["java"], CFG["title_secondary"]) in ph
    assert not any("berlin" in t or "germany" in t for t, _ in ph)
    assert P.role_phrases(_user()) == []
    assert P.exp_years(_user(stage="exp_2_5")) == CFG["stage_years"]["exp_2_5"]
    assert P.exp_years(_user(exp_years=4.5)) == 4.5
    assert P.languages(_user(country="DE")) == (frozenset({"en", "de"}), False)
    assert P.languages(_user(languages=["EN", "fr"])) == (frozenset({"en", "fr"}), True)
    assert P.countries_ok(_user(country="IN", countries_ok=["de", "IN"])) == ("DE", "IN")


def test_round1_gates_and_fits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_fixture(tmp_path, with_upstream=True)
    st = pl.DataFrame({"uid": [f"j{i:02d}" for i in range(30)], "exp_min": [None] * 30, "langs_required": [None] * 30},
                      schema_overrides={"exp_min": pl.Float32, "langs_required": pl.List(pl.String)})
    st = st.with_columns(pl.when(pl.col("uid") == "j03").then(5.0).when(pl.col("uid") == "j08").then(2.0)
                         .otherwise("exp_min").alias("exp_min"),
                         pl.when(pl.col("uid") == "j11").then(pl.lit(["de"])).otherwise("langs_required")
                         .alias("langs_required"))
    C.write(st.with_columns(exp_max=None, qual_level=None, sections_found=None, must_haves=None, must_have_w=None,
                            confidence=0.9), "job_structure", dev=True)
    from ml.slices.daily_match.match import Matcher
    m = Matcher(dev=True, verbose=False)
    demo = P.load_users(True).filter(pl.col("user_id") == "real:demo").to_dicts()[0]   # year_3_4 -> exp_0_2, 1 yr
    ix = np.array([3, 8, 0, 11])
    fit, gated = m.exp_fit(demo, ix)
    assert demo["stage"] == "exp_0_2"                            # students are part of 0-2 years since 2026-12-09
    assert gated.tolist() == [True, False, False, False]        # 5 yrs asked: gated; 2 yrs: within the 0-2 years slack
    assert fit[2] == 1.0 and 0 < fit[1] < 1
    fit, gated = m.exp_fit({**demo, "stretch": True}, ix)       # stretch: 2 yrs penalised, not gated; 5 still gated
    assert gated.tolist() == [True, False, False, False]
    assert 0 < fit[1] < 1
    lv = P.normalize_users(pl.DataFrame([{**demo, "level_hi": None, "stretch": True}])).row(0, named=True)
    assert (lv["level_lo"], lv["level_hi"]) == (-1, 1)
    keep, _ = m.user_filter({**demo, "level_lo": -3, "level_hi": 3, "country": "IN"}, ix)
    assert not keep[0]
    bad, known = m.lang_missing({**demo, "languages": ["en"]}, ix)
    assert bad.tolist() == [False, False, False, True] and known
    de_ok = m.lang_missing({**demo, "country": "DE"}, ix)[0]      # languages unknown: English + German assumed
    assert not de_ok.any()
    # title fit: j00 "LLM Evaluation Engineer" names the target role, j05 "Accountant" nothing
    tf = m.title_fit({**demo, "target_text": "LLM evaluation engineer / AI engineer"}, np.array([0, 5, 7]))
    assert tf[0] == pytest.approx(1.0) and tf[1] == 0 and 0 < tf[2] <= 1
    assert not m.title_fit({**demo, "user_id": "x", "target_text": None}, np.array([0, 5])).any()


def test_abroad_only_drops_home_office_jobs():
    from ml.slices.daily_match.match import Matcher
    m = Matcher(dev=True, verbose=False)
    c = "IN"
    ix = np.flatnonzero(m.country_mask(c) & m.onsite_like)[:200]
    ix = np.concatenate([ix, np.flatnonzero(m.country_mask(c) & m.remote_any)[:50]])
    import polars as pl
    from ml.core import contracts
    from ml.slices.daily_match import profiles as P
    u = P.normalize_users(pl.read_parquet(contracts.path("user_profiles", dev=True))
                          .filter(pl.col("user_id") == "real:demo")).to_dicts()[0]
    u.update(level_lo=-6, level_hi=6, open_to_relocate=True)
    k0, _ = m.user_filter(u, ix)
    k1, _ = m.user_filter({**u, "abroad_only": True}, ix)
    home_office = m.country_mask(c)[ix] & m.onsite_like[ix]
    assert k0[home_office].any() and not k1[home_office].any()
    assert (k1[~home_office] == k0[~home_office]).all()        # remote jobs unaffected


def test_user_recency_window():
    from ml.slices.daily_match.match import Matcher
    import polars as pl
    from ml.core import contracts
    from ml.slices.daily_match import profiles as P
    m = Matcher(dev=True, verbose=False)
    u = P.normalize_users(pl.read_parquet(contracts.path("user_profiles", dev=True))
                          .filter(pl.col("user_id") == "real:demo")).to_dicts()[0]
    u.update(level_lo=-6, level_hi=6, open_to_relocate=True, countries_ok=None)
    ix = np.arange(min(m.n, 20000))
    k0, _ = m.user_filter(u, ix)
    k7, _ = m.user_filter({**u, "max_age_days": 7}, ix)
    k7u, _ = m.user_filter({**u, "max_age_days": 7, "include_undated": True}, ix)
    age = m.age[ix]
    assert not (k7 & (np.isnan(age) | (age > 7))).any()            # nothing older than a week, nothing undated
    assert (k7u & np.isnan(age)).sum() == (k0 & np.isnan(age)).sum()  # undated come back when asked for
    assert (k7 == (k0 & (age <= 7))).all()


def test_pay_floor_unlisted_estimate(monkeypatch):
    """A floor vs a job with no stated pay: with "estimate", it passes only when its conservative estimate reaches the
    floor; jobs with neither stated pay nor an estimate are dropped by a floor; stated pay keeps the old rule."""
    from ml.slices.daily_match.match import Matcher
    from ml.slices.daily_match.config import CFG
    import polars as pl
    from ml.core import contracts
    from ml.slices.daily_match import profiles as P
    m = Matcher(dev=True, verbose=False)
    u = P.normalize_users(pl.read_parquet(contracts.path("user_profiles", dev=True))
                          .filter(pl.col("user_id") == "real:demo")).to_dicts()[0]
    u.update(level_lo=-6, level_hi=6, open_to_relocate=True, countries_ok=None, work_modes=None)
    ix = np.arange(min(m.n, 20000))
    unl = np.isnan(m.pay_hi[ix])
    assert unl.any() and (~unl).any()
    rng = np.random.default_rng(0)
    est = np.where(rng.random(m.n) < 0.5, np.float32(150_000), np.float32(40_000)).astype(np.float32)
    est[rng.random(m.n) < 0.1] = np.nan                       # no estimate
    m.pay_est_lo = est
    floor = {"onsite": 100_000.0, "hybrid": 100_000.0, "remote": 100_000.0}
    k0, _ = m.user_filter(u, ix)
    monkeypatch.setitem(CFG, "pay_floor_unlisted", "pass")
    kp, _ = m.user_filter({**u, "pay_floor_usd": floor}, ix)
    monkeypatch.setitem(CFG, "pay_floor_unlisted", "estimate")
    ke, _ = m.user_filter({**u, "pay_floor_usd": floor}, ix)
    e = est[ix]
    assert (kp[unl] == k0[unl]).all()                                    # old rule: unlisted always pass
    assert not (ke & unl & (e < 100_000)).any()                          # estimated below the floor: gone
    assert not (ke & unl & np.isnan(e)).any()                            # no pay, no estimate: gone under a floor
    assert (ke[unl & (e >= 100_000)] == k0[unl & (e >= 100_000)]).all()  # confidently above: kept
    assert (ke[~unl] == kp[~unl]).all()                                  # stated pay: same rule either way


def test_every_iso_country_but_no_codes_from_titles():
    """Users can be based in any ISO country (Serbia once dropped the location filter); 2-letter capitals in free text
    stay limited to the main job markets, so "AI" or "ML" in a title is not Anguilla or Mali."""
    for x in ("RS", "rs", "SRB", "Serbia", "Bosnia and Herzegovina", "Côte d'Ivoire", "UK", "Deutschland"):
        assert J.normalize_country(x) is not None, x
    assert J.normalize_country("RS") == "RS" and J.normalize_country("SRB") == "RS"
    assert J.normalize_country("Narnia") is None
    assert J.countries_from_text("AI Engineer (ML), BI") == []
    assert "RS" in J.REGION_COUNTRIES["EUROPE"]


def test_experience_range_fit_gate_and_reasons():
    """A chosen range (2026-12-10): levels inside it fit 1 and pass the band; the years gate reads the top stage;
    a range ending at new grad gates tightly."""
    from ml.slices.daily_match.match import Matcher
    m = Matcher(dev=True, verbose=False)
    u = P.apply_exp_range(_user(level=1, exp_range=["exp_2_5", "new_grad"]))
    assert u["exp_range"] == ["new_grad", "exp_2_5"] and u["level_span"] == (0, 2)
    assert (u["level_lo"], u["level_hi"]) == (-1, 1)
    sure = np.flatnonzero(m.level_sure)
    ix = np.array([sure[m.level[sure] == lv][0] for lv in (0, 1, 2, 3, 4)])
    fit = m.level_fit(u, ix)
    conf = m.level_conf[ix]
    assert np.allclose(fit[:3], conf[:3] + (1 - conf[:3]) * CFG["level_unsure"])   # inside the range: full fit
    assert (fit[:3] > fit[3]).all() and fit[4] <= fit[3] + 1e-6
    keep, _ = m.user_filter({**u, "max_age_days": None, "countries_ok": None, "open_to_relocate": True}, ix)
    assert not keep[3] and not keep[4]                               # above the range: out of the band
    assert not m.tight({**u, "level": 3})                            # a chosen range is never tightened
    yrs = np.flatnonzero(~np.isnan(m.exp_min))
    j0, j1, j4 = (yrs[m.exp_min[yrs] == v][0] for v in (0.0, 1.0, 4.0))
    _, g = m.exp_fit(P.apply_exp_range(_user(exp_range=["new_grad", "new_grad"])), np.array([j0, j1, j4]))
    assert g.tolist() == [False, True, True]                         # new grad only: 1 year asked is too many
    _, g = m.exp_fit(P.apply_exp_range(_user(exp_range=["new_grad", "exp_2_5"])), np.array([j0, j1, j4]))
    assert g.tolist() == [False, False, False]                       # up to 2-5 years: 3 + 2 slack
    assert R.level_reason(2, 0.9, 1, 0.6, (0, 2)) == "mid role, in your range"
    assert R.level_reason(4, 0.9, 1, 0.6, (0, 2)) == "lead_staff role, 2 steps above your range"
    assert R.level_reason(0, 0.9, 1, 0.6, (1, 1)) == "intern role, 1 step below your range"


def test_company_group_filter():
    from ml.slices.daily_match.match import Matcher
    m = Matcher(dev=True, verbose=False)
    ix = np.arange(min(m.n, 30000))
    u = {**_user(level_lo=-6, level_hi=6), "countries_ok": None, "open_to_relocate": True}
    k0, _ = m.user_filter(u, ix)
    ks, _ = m.user_filter({**u, "company_groups": ["early_startup"]}, ix)
    kh, _ = m.user_filter({**u, "hide_staffing": True}, ix)
    g = m.company_group[ix]
    assert ks.any() and (g[ks] == "early_startup").all() and (ks == (k0 & (g == "early_startup"))).all()
    assert (k0 & (g == "staffing")).any() and not (kh & (g == "staffing")).any()
    assert (kh[g != "staffing"] == k0[g != "staffing"]).all()


def test_mix_levels_shares_the_list():
    from ml.slices.daily_match.match import _mix_levels
    order = np.arange(12)
    level = np.array([2] * 9 + [1, 1, 0])                # score order: nine mid jobs first
    out = _mix_levels(order, level, (0, 2), {})
    assert sorted(out.tolist()) == order.tolist()
    assert sorted(level[out[:3]].tolist()) == [0, 1, 2]   # even: one of each level in the first three
    assert out[:3].tolist() == [11, 9, 0]                 # best of each level, lowest level first on ties
    w = _mix_levels(np.arange(10), np.array([1] * 5 + [2] * 5), (1, 2), {1: 1.5})    # 60 / 40
    assert (np.array([1] * 5 + [2] * 5)[w[:5]] == 1).sum() == 3
    z = _mix_levels(order, level, (0, 2), {2: 0})        # zero weight: mid only after the rest
    assert level[z[:3]].tolist() == [0, 1, 1] and (level[z[3:]] == 2).all()


def test_company_groups_apply_before_retrieval():
    """Only early startups: the candidate pool is drawn from early-startup jobs, not cut down from all of them."""
    from ml.slices.daily_match.match import Matcher
    m = Matcher(dev=True, verbose=False)
    u = _user(query_text="machine learning engineer python pytorch", level_lo=-1, level_hi=1)
    _, all_ix, *_ = m.retrieve("g_all", [u])
    _, st_ix, *_ = m.retrieve("g_st", [{**u, "company_groups": ["early_startup"]}])
    assert len(st_ix) and (m.company_group[st_ix] == "early_startup").all()
    assert len(st_ix) > (m.company_group[all_ix] == "early_startup").sum()      # more startups than the plain pool had


def test_company_filter_drops_unrelated_fill():
    """With a company-type filter, jobs that fit neither the user's roles nor their role type are not shown."""
    from ml.slices.daily_match.match import Matcher
    m = Matcher(dev=True, verbose=False)
    u = {**_user(query_text="machine learning engineer python pytorch", target_text="Machine Learning Engineer",
                 level_lo=-1, level_hi=1), "countries_ok": None, "open_to_relocate": True, "max_age_days": None,
         "company_groups": ["early_startup", "scaleup"], "roles_explicit": True}
    m.prepare_queries({"g": [u]})
    rows, _, fulls, _ = m.match_group("g", [u], keep_all_for=(u["user_id"],))
    full = fulls[u["user_id"]]
    assert full.height and ((full["title_fit"] >= 0.5) | (full["arch_fit"] >= 0.5)).all()
