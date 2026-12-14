"""CPU-only tests: persona grid, resume cleaning/rendering, prompts, stratified sampling, metrics, contract."""
import numpy as np
import polars as pl

from ml.core import contracts
from ml.slices.label_pairs import gen_users, metrics, prompts, sample

RAW = """target: backend engineer roles in Berlin, open to platform work

Education
TU Berlin, Berlin  Oct 2016 – Sep 2020, BSc Computer Science

Technical Skills
Languages: Go, Python, SQL
Infra: Kubernetes, Terraform, AWS

Experience
**Acme Payments**, Backend Engineer, Berlin, Jan 2022 – Present
• Built a Go ledger service handling 4k requests/s with p99 under 40 ms, sharded over 6 PostgreSQL nodes
• Cut deploy time from 25 to 6 minutes by moving 30 services to Helm charts and GitHub Actions; contact me at a@b.com
Small Co, Software Engineer, Berlin, Oct 2020 – Dec 2021
- Wrote REST APIs in Python for an internal billing tool used by 200 people across finance and operations teams

Projects
Raft KV | Go, gRPC
- Implemented a Raft-based key-value store with snapshotting and membership changes, tested with Jepsen-style faults
"""


def test_specs_cover_grid_and_are_deterministic():
    a, b = gen_users.sample_specs(400, seed=7), gen_users.sample_specs(400, seed=7)
    assert a == b and len({s["user_id"] for s in a}) == 400
    assert {s["stage"] for s in a} == set(contracts.PERSONA_STAGES)
    assert len({s["arch"] for s in a}) >= 12
    markets = {s["market"] for s in a}
    assert {"US", "IN", "UK", "DE", "NL", "FR", "ES", "PL", "remote"} <= markets
    us = sum(s["market"] == "US" for s in a)
    assert us > sum(s["market"] == "IN" for s in a)  # weighted like the corpus


def test_clean_and_render_round_trip():
    target, body = gen_users.clean(RAW)
    assert target.startswith("backend engineer")
    assert "**" not in body and "a@b.com" not in body and "- Built a Go ledger" in body
    s = gen_users.sample_specs(1)[0]
    txt = gen_users.render(s, target, body, "m")
    head = txt.split("\n\n", 1)[0].split("\n")
    assert [h.split(":")[0] for h in head] == ["user_id", "stage", "country", "target", "source"]
    assert gen_users.clean("no target line\nEducation\nx") is None


def test_candidate_block_decodes_header():
    txt = "user_id: rsyn:0001\nstage: exp_2_5   (2-5 years of work)\ncountry: DE   (based in Berlin)\ntarget: backend\nsource: x\n\nEducation\nTU"
    c = prompts.candidate_block(txt)
    assert "rsyn" not in c and "source" not in c
    assert c.startswith("Career stage: professional with 2-5 years") and "Based in: DE" in c and "Target roles: backend" in c


def test_prompt_halves_and_rubrics():
    pre = prompts.user_prefix("v2", "stage: new_grad\n\nSkills\nGo")
    suf = prompts.job_suffix(prompts.job_block({"title": "SRE", "company": "X", "location": "Remote"}, "desc"))
    assert pre.endswith("\n\n") and "CANDIDATE" in pre and "Check in this order" in pre
    assert suf.startswith("JOB POSTING\nTitle: SRE") and suf.endswith(prompts.QUESTION)
    assert prompts.RUBRICS["v3"].startswith(prompts.RUBRICS["v2"])


def test_query_text_uses_target_skills_and_headers():
    q = sample.query_text("target: data engineer\n\nTechnical Skills\nData: Spark, dbt\n\nExperience\nAcme, Data Engineer, 2021 – Present\n- built things")
    assert q.startswith("data engineer.") and "Spark, dbt" in q and "Acme, Data Engineer" in q and "built things" not in q


def test_stratify_counts_and_disjoint():
    rng = np.random.default_rng(0)
    ranked = np.arange(1000)[::-1]
    out = sample.stratify(ranked, 5000, rng, exclude=[999])
    js = [j for j, _ in out]
    assert len(out) == 60 and len(set(js)) == 60 and 999 not in js
    strata = [s for _, s in out]
    assert strata.count("top20") == 20 and strata.count("mid21_200") == 25 and strata.count("random") == 15
    assert [j for j, s in out if s == "top20"] == list(range(998, 978, -1))


def test_metrics():
    assert metrics.weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert metrics.weighted_kappa([0, 1, 2, 3], [3, 2, 1, 0]) < 0
    assert abs(metrics.spearman([1, 2, 3], [2, 4, 9]) - 1) < 1e-9
    assert np.allclose(metrics.expected_grade([[0, 0, 0.5, 0.5]]), [2.5])


def test_pair_labels_contract():
    df = pl.DataFrame({"user_id": ["rsyn:0001"], "uid": ["u"], "grade": [2], "p0": [0.1], "p1": [0.2], "p2": [0.6],
                       "p3": [0.1], "stratum": ["top20"], "model": ["m|v2"], "mass": [0.99]})
    v = contracts.validate(df, "pair_labels")
    assert v.schema["grade"] == pl.Int8 and v.schema["p3"] == pl.Float32 and "mass" not in v.columns
