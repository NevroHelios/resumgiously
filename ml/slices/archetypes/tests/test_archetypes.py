"""Small-fixture tests for C6 (no corpus needed), plus checks on the dev outputs when they exist."""
import os

import numpy as np
import polars as pl
import pytest

from ml.core import contracts
from ml.slices.archetypes import families as FAM, features as F, model as M


def test_title_tokens():
    assert F.title_tokens("Senior Data Engineer (m/w/d)") == ["data", "engineer"]
    assert F.title_tokens("Krankenpfleger (m/w/d) - Teilzeit") == ["krankenpfleger"]
    assert F.title_tokens("Conducteur de bus (H/F)") == ["conducteur", "bus"]
    assert F.title_tokens("システム運用") == ["シス", "ステ", "テム", "ム運", "運用"]
    assert F.title_tokens(None) == []


def _fixture(n_per=40, seed=0):
    """Three clean role types: backend (python/sql/docker), nursing (patient care/first aid), sales (crm/negotiation)."""
    rng = np.random.default_rng(seed)
    roles = {"backend": (["python", "sql", "docker", "aws", "git"], "backend engineer"),
             "nurse": (["patient_care", "first_aid", "medication", "hygiene"], "registered nurse"),
             "sales": (["crm", "negotiation", "salesforce", "cold_calling"], "account executive")}
    js, jobs = [], []
    for r, (skills, title) in roles.items():
        for i in range(n_per):
            uid = f"{r}{i}"
            k = rng.integers(3, len(skills) + 1)
            for s in rng.choice(skills, k, replace=False):
                js.append((uid, s, "requirements"))
            jobs.append((uid, title))
    for i in range(10):                              # title-only jobs: no skills at all (the non-English fallback case)
        jobs.append((f"nt{i}", "registered nurse night shift"))
    return (pl.DataFrame(js, schema=["uid", "skill_id", "section"], orient="row"),
            pl.DataFrame(jobs, schema=["uid", "title"], orient="row"))


def _fit(k=3):
    js, jobs = _fixture()
    jobs = jobs.with_columns(tokens=pl.col("title").map_elements(F.title_tokens, return_dtype=pl.List(pl.String)))
    tf = F.skill_tf(js)
    voc = F.Vocab.fit(tf, jobs, jobs.height, min_df_skill=2, min_df_tok=2, max_df=1.0)
    X, n = voc.rows(jobs["uid"].to_list(), tf, jobs["tokens"].to_list())
    H = M.fit_nmf(X, k, seed=0)
    return jobs, voc, X, H, n


def test_nmf_recovers_roles_and_title_fallback():
    jobs, voc, X, H, n = _fit()
    W = M.transform(X, H)
    dom = W.argmax(axis=1)
    uids = jobs["uid"].to_list()
    grp = {r: {dom[i] for i, u in enumerate(uids) if u.startswith(r)} for r in ("backend", "nurse", "sales", "nt")}
    assert all(len(v) == 1 for v in grp.values()), grp
    assert len({next(iter(grp[r])) for r in ("backend", "nurse", "sales")}) == 3
    assert grp["nt"] == grp["nurse"]                 # skill-less jobs land on the nurse archetype via title tokens
    assert (n[-10:] == 0).all()


def test_top_mix_and_stability():
    _, _, X, H, _ = _fit()
    W = M.transform(X, H)
    ids, ws = M.top_mix(W)
    assert all(abs(sum(w) - 1) < 1e-5 for w in ws if w)
    assert all(w == sorted(w, reverse=True) for w in ws)
    st, _ = M.stability(H, H)
    assert st > 0.999
    assert M.transform(X[:0], H).shape == (0, H.shape[0])


def test_families_and_filler():
    js, _ = _fixture()
    fam, stats = FAM.skill_families(js.select("uid", "skill_id").unique())
    # coarse level separates the three roles; the fine level (resolution 4) may split a 5-skill clique on this tiny graph
    f = dict(zip(fam["skill_id"], fam["coarse"]))
    assert f["python"] == f["sql"] and f["patient_care"] == f["first_aid"] and f["python"] != f["patient_care"]
    assert stats["n_coarse"] == 3 and stats["n_fine"] >= stats["n_coarse"]
    assert fam["family"].str.starts_with("c").all()
    fl = FAM.filler_score(np.array([0, 2, 6, 10]), np.array([0, 1, 1, 3]))
    assert fl[0] == 1.0 and fl[3] == 0.0 and fl[1] > fl[2] > fl[3]


def test_save_load_roundtrip(tmp_path):
    _, voc, X, H, _ = _fit()
    M.save(H, voc, 3, "t", model_dir=str(tmp_path))
    H2, voc2, spec = M.load("t", model_dir=str(tmp_path))
    assert np.allclose(H, H2) and voc2.skills == voc.skills and spec["k"] == 3


DEV = contracts.path("job_archetypes", dev=True)


@pytest.mark.skipif(not os.path.exists(DEV), reason="dev outputs not built")
def test_dev_outputs_contract():
    jt = pl.read_parquet(DEV)
    a = pl.read_parquet(contracts.path("archetypes", dev=True))
    contracts.validate(jt, "job_archetypes")
    contracts.validate(a, "archetypes")
    assert abs(a["share"].sum() - 1) < 1e-3
    assert jt["arch_ids"].list.len().max() <= M.TOP_N
    assert (jt["arch_ids"].list.len() > 0).mean() > 0.9   # title fallback gives almost every job an archetype
    sd = pl.read_parquet(contracts.path("skills_dict", dev=True))
    if sd["family"].is_not_null().sum() == 0:   # known gap (README "Gaps"): skills_dict rebuilt after C6 dropped families
        pytest.xfail("skills_dict.family is all null: re-run archetypes with --write-families / --dev")
    assert sd["family"].is_not_null().mean() > 0.05
