"""select.py on a tiny fixture parquet: CPU only, no model or corpus needed."""
import json

import polars as pl
import pytest

from ml.slices.embed_jobs import select as S

OCC = "http://data.europa.eu/esco/occupation/"
ISCO = {OCC + "aaaa-1": ["2512.1", "software developer"],      # 25xx -> it
        OCC + "bbbb-2": ["2144.1", "mechanical engineer"],     # 214x -> technical
        OCC + "cccc-3": ["8342.8", "scraper operator"]}        # non_tech

SW3 = "We use python, sql and docker every day."
SW6 = "Stack: python, sql, docker, kubernetes, aws, react."

ROWS = [  # uid, title, description, occupation uri (EURES only), expected bucket
    ("t_it_title", "Senior Software Engineer", "Build things.", None, "it"),
    ("t_it_code", "Mitarbeiter (m/w/d)", "Allgemeine Aufgaben.", OCC + "aaaa-1", "it"),
    ("t_code_beats_title", "Python Developer", SW3, OCC + "cccc-3", None),   # non-tech code: IT title ignored
    ("t_tech_sw", "Mechanical Engineer", SW3, None, "tech_sw"),
    ("t_tech_no_sw", "Mechanical Engineer", "CAD drawings and tolerances.", None, None),
    ("t_tech_code_sw", "Mitarbeiter", SW3, OCC + "bbbb-2", "tech_sw"),
    ("t_research_sw", "Research Scientist", SW3, None, "tech_sw"),
    ("t_dense_sw", "Office Manager", SW6, None, "tech_sw"),                 # no code + >= 6 terms
    ("t_light_sw", "Office Manager", SW3, None, None),
    ("t_nurse", "Registered Nurse", "Patient care.", None, None),
]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    cache = tmp_path / "isco.json"
    cache.write_text(json.dumps(ISCO), encoding="utf-8")
    monkeypatch.setattr(S, "CACHE", str(cache))
    df = pl.DataFrame({
        "uid": [r[0] for r in ROWS], "title": [r[1] for r in ROWS], "company": ["acme"] * len(ROWS),
        "description": [r[2] for r in ROWS], "restricted": [i % 2 == 0 for i in range(len(ROWS))],
        "extra": [json.dumps({"occupations": [r[3]]} if r[3] else {}).encode() for r in ROWS],
    }, schema_overrides={"extra": pl.Binary})
    p = tmp_path / "jobs.parquet"
    df.write_parquet(p)
    return str(p)


def test_buckets(corpus):
    got = dict(S.select(corpus).select("uid", "bucket").iter_rows())
    want = {r[0]: r[4] for r in ROWS if r[4] is not None}
    assert got == want


def test_output_columns(corpus):
    out = S.select(corpus)
    assert out.columns == ["uid", "title", "company", "description", "restricted", "bucket"]
    assert set(out["bucket"]) <= {"it", "tech_sw"}
    assert out["restricted"].dtype == pl.Boolean
