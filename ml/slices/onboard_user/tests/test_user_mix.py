"""user_mix (C7 on top of C6): a tiny in-memory model, plus real:demo against the saved dev model when it exists."""
import json
import os

import numpy as np
import pytest

from ml.core import contracts
from ml.slices.onboard_user import parse, profile, skills, user_mix


def _tiny_model(tmp_path):
    # 2 archetypes: backend (python, docker | 'backend', 'engineer') and nurse (patient_care | 'nurse')
    skills_, tokens = ["python", "docker", "patient_care"], ["backend", "engineer", "nurse"]
    H = np.array([[0.6, 0.6, 0, 0.4, 0.3, 0], [0, 0, 0.8, 0, 0, 0.6]], np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True)
    np.savez(tmp_path / "model_t.npz", H=H, skill_idf=np.ones(3, np.float32), token_idf=np.ones(3, np.float32))
    json.dump(dict(k=2, skills=skills_, tokens=tokens, title_stop=["senior"]), open(tmp_path / "model_t.json", "w"))
    return user_mix.ArchModel(day="t", model_dir=str(tmp_path))


def test_mix_follows_skills_and_target(tmp_path):
    m = _tiny_model(tmp_path)
    ids, w = m.mix(["python", "docker"], [1.0, 0.8], None)
    assert ids == [0] and w == [1.0]
    ids, w = m.mix(["python", "docker"], [1.0, 0.8], "Senior Nurse")       # stated target pulls in archetype 1
    assert set(ids) == {0, 1} and abs(sum(w) - 1) < 1e-3
    assert m.mix([], [], None) == ([], [])
    assert m.mix(["unknown"], [1.0], "astronaut") == ([], [])


def test_missing_model_is_empty(tmp_path):
    m = user_mix.ArchModel(day="nope", model_dir=str(tmp_path))
    assert not m.ok and m.mix(["python"], [1.0], "x") == ([], [])


def test_entropy():
    assert user_mix.entropy([1.0]) == 0.0
    assert user_mix.entropy([0.2] * 5) == pytest.approx(1.0)


MODEL = os.path.join(user_mix.MODEL_DIR, f"model_{contracts.DAY}.npz")


@pytest.mark.skipif(not os.path.exists(MODEL), reason="C6 model not built")
def test_demo_top_archetype_is_ai_engineering():
    import polars as pl
    m = user_mix.ArchModel()
    row, _ = profile.build_profile(parse.load("eval/users/real_demo.txt"), skills.get_matcher(dev=True))
    ids, w = m.mix(row["skill_ids"], row["skill_w"], row["target_text"])
    assert ids and abs(sum(w) - 1) < 1e-3
    a = pl.read_parquet(contracts.path("archetypes", dev=True))
    top = a.filter(pl.col("arch_id") == ids[0]).row(0, named=True)
    text = " ".join(top["top_skills"] + top["top_titles"]).lower()
    assert any(k in text for k in ("llm", "machine learning", "ai ", "artificial intelligence", "data scien", "ml")), text


def test_stated_role_anchors_dominant_archetype(tmp_path):
    # archetype 0 = platform (ci_cd, docker | 'platform'), 1 = qa (test_automation | 'qa', 'test');
    # 'engineer' is a ubiquitous title word (low idf) and must not decide the anchor
    skills_, tokens = ["ci_cd", "docker", "test_automation"], ["platform", "qa", "test", "engineer"]
    H = np.array([[0.6, 0.6, 0.0, 0.5, 0.0, 0.0, 0.9], [0.0, 0.0, 0.7, 0.0, 0.4, 0.4, 0.1]], np.float32)
    np.savez(tmp_path / "model_q.npz", H=H, skill_idf=np.ones(3, np.float32),
             token_idf=np.array([6.0, 6.0, 6.0, 3.0], np.float32))
    json.dump(dict(k=2, skills=skills_, tokens=tokens, title_stop=[]), open(tmp_path / "model_q.json", "w"))
    m = user_mix.ArchModel(day="q", model_dir=str(tmp_path))
    sk, w = ["ci_cd", "docker", "test_automation"], [1.0, 1.0, 0.4]       # tool overlap outweighs the QA skill
    ids, _ = m.mix(sk, w, None)
    assert ids[0] == 0                                                    # without a stated role: platform
    ids, ws = m.mix(sk, w, "QA automation test engineer roles (Selenium, Jenkins, Docker)")
    assert ids[0] == 1 and ws[0] > 0.5                                    # the stated QA role is dominant
