"""Persona simulation on the REAL daily_match matcher (wave 3). Entry point: simulate.py --matcher daily_match.
See simulate.py's docstring for the design; this module holds the machinery.

Other slices are loaded by module path (importlib), as load_test does, so evaluate keeps no static import of them.
"""
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from importlib import import_module

import numpy as np
import polars as pl

from ml.core import contracts as C

SHOW_K = 10          # the matcher's top k is shown as is: daily_match itself never re-shows a job from the user's
                     # impressions of the last CFG["shown_window_days"] days (plugin.set_context), and reserves its
                     # exploration slot; the simulation only feeds it the impressions it logged
ARCH_MIN = 0.3       # a job fits an archetype when its loading on it is >= this
ARMS = ("frozen", "attribution", "naive", "oracle")
START = datetime(2026, 12, 8, 9)

# behaviour model (assumed)
P_COMPANY_REPLY, P_OPEN, P_LIKE_REPLY, P_NEG_REPLY, P_SPECIFIC, P_NOISE_OPEN = 0.5, 0.6, 0.35, 0.3, 0.6, 0.05
TEMPLATES = {   # reply texts per behaviour; some are phrased so C13 misses them (realistic parser noise)
    "like": ["looks great!", "nice one 👍", "applied", "accha hai ye", "Gefällt mir", "apply kar diya", "interested!",
             "sounds promising, saving it"],
    "company": ["never {c} again", "not interested in {c}", "{c} mat bhejo", "Nicht bei {c}, danke",
                "I interviewed at {c} and they ghosted me"],
    "archetype": ["not my field", "wrong kind of job", "ye mera kaam nahi hai", "Das ist nicht mein Bereich",
                  "not the type of work I want", "I'm a designer, why this?"],
    "level": ["too senior for me", "they want 5+ years, I have 1", "itna experience nahi hai", "Zu senior für mich"],
    "location": ["only looking for remote", "sirf remote chahiye", "Nur remote bitte, kein Büro",
                 "it says 5 days in office, no thanks"],
    "pay": ["salary isn't mentioned, not interested", "no salary listed, skip", "Kein Gehalt angegeben, nein danke",
            "paisa ka kuch nahi likha, skip"],
    "generic": ["not interested", "nah", "skip", "meh", "nahi yaar", "Nein danke"],
}


@dataclass
class Truth:
    persona: str
    arch: set
    level_lo: int
    level_hi: int
    remote_only: bool
    needs_salary: bool
    avoid: dict = field(default_factory=dict)      # company_key -> display name
    traits: tuple = ()


# ---------------------------------------------------------------- world
def load_world(dev=True, pool_k=SHOW_K):
    cfg = import_module("ml.slices.daily_match.config").CFG
    cfg["ann"] = False           # GPU is busy; synthetic users have no text, so ANN would only add group words
    cfg["top_k"] = pool_k
    plugin = import_module("ml.slices.daily_match.plugin")
    plugin._STATE.clear()
    plugin.setup({"dev": dev})
    m = plugin._STATE["m"]
    ja = C.read("job_archetypes", dev=dev, lazy=False).select("uid", "arch_ids", "arch_w")
    jobs = (m.jobs.select("uid", "company", "company_key", "title", "level", "level_conf", "loc_mode",
                          pl.col("elig_countries").alias("countries"), "has_salary")
            .join(ja, on="uid", how="left")
            .with_columns(pl.col("loc_mode").is_in(["remote_global", "remote_region", "remote_unspecified"])
                          .alias("remote"), pl.col("arch_ids").fill_null([]), pl.col("arch_w").fill_null([])))
    return plugin, import_module("ml.slices.daily_match.profiles"), jobs


def onboarding_text(arch_ids, arch_w, arch_text: dict) -> str:
    """Stand-in for resume text: C6 top titles + skills of the STARTING archetypes (share >= 0.15). Fixed for the
    whole run, so the user's own BM25 list keeps pulling toward the onboarding profile, as a real resume would."""
    parts = []
    for a, w in zip(arch_ids, arch_w):
        if w >= 0.15 and int(a) in arch_text:
            titles, skills = arch_text[int(a)]
            parts.append(" ".join(list(titles)[:3] + list(skills)[:6]))
    return "; ".join(parts)


def sample_users(n, seed, with_text=False, dev=True) -> list[dict]:
    syn = (pl.scan_parquet(C.path("user_profiles", dev=False)).filter(pl.col("arch_ids").list.len() >= 2)
           .collect())
    rows = syn.sample(min(n, syn.height), seed=seed).to_dicts()
    at = {int(a): (t or [], s or []) for a, t, s in
          C.read("archetypes", dev=dev, lazy=False).select("arch_id", "top_titles", "top_skills").iter_rows()}
    for r in rows:
        if with_text:
            r["query_text"] = onboarding_text(r["arch_ids"], r["arch_w"], at)
        r["never_companies"] = []
        if (r.get("target_text") or "").startswith("arch:"):
            r["target_text"] = None          # placeholder, nulled exactly as daily_match.profiles.load_users does
        r["level_lo"] = -1 if r["level_lo"] is None else r["level_lo"]
        r["level_hi"] = 1 if r["level_hi"] is None else r["level_hi"]
    return rows


def run_matcher(plugin, profiles_mod, users: list[dict], impressions: list[dict] | None = None,
                date: str | None = None) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """-> (shown: the matcher's picks, already-shown jobs excluded by the matcher; ranked: the top SHOW_K of the
    profile's full ranking with already-shown jobs included, for the profile-quality metric)."""
    imp = (pl.DataFrame(impressions, schema_overrides={"opened_at": pl.Datetime("us"), "shown_at": pl.Datetime("us")})
           if impressions else None)
    plugin.set_context(imp, date)
    groups = {}
    for u in users:
        groups.setdefault(profiles_mod.group_key(u), []).append(u)
    schema = C.SCHEMAS["user_profiles"]
    shown, ranked = {}, {}
    for gk, ms in groups.items():
        df = pl.DataFrame([{k: u.get(k) for k in schema} for u in ms], schema=schema)
        res, fulls = plugin.match_group(gk, df, keep_all=True)
        for uid_, g in res.sort("rank").group_by("user_id", maintain_order=True):
            shown[uid_[0]] = g["uid"].to_list()
        for uid_, f in fulls.items():
            ranked[uid_] = f["uid"].head(SHOW_K).to_list()
    return shown, ranked


# ---------------------------------------------------------------- truth + behaviour
def make_truth(u: dict, rng, day0_shown: list[str], jf: dict) -> Truth:
    ids, ws = list(u["arch_ids"]), list(u["arch_w"])
    company_only = rng.random() < 0.25
    traits = []
    drift = (not company_only) and rng.random() < 0.4
    if drift:
        arch = {int(ids[1])}
        traits.append("drift")
    else:
        arch = {int(ids[0])} | ({int(ids[1])} if ws[1] >= 0.3 else set())
    lo, hi = int(u["level_lo"]), int(u["level_hi"])
    if not company_only and hi >= 1 and rng.random() < 0.3:
        hi = 0
        traits.append("level")
    remote = bool(u.get("remote_only"))
    if not company_only and not remote and rng.random() < 0.2:
        remote = True
        traits.append("remote")
    salary = bool(u.get("hide_no_salary"))
    if not company_only and not salary and rng.random() < 0.15:
        salary = True
        traits.append("pay")
    avoid = {}
    if company_only or rng.random() < 0.6:
        cos = list(dict.fromkeys(jf[j]["company_key"] for j in day0_shown if j in jf and jf[j]["company_key"]))
        k = min(len(cos), int(rng.integers(1, 3)))
        for c in rng.choice(cos, size=k, replace=False) if k else []:
            avoid[str(c)] = next(jf[j]["company"] for j in day0_shown if jf[j]["company_key"] == c)
        if avoid:
            traits.append("company")
    return Truth("company_only" if company_only else "mixed", arch, lo, hi, remote, salary, avoid, tuple(traits))


def failing(t: Truth, u: dict, f: dict) -> list[str]:
    """Hidden-truth factors this job fails (empty = relevant). Company first: it trumps everything."""
    out = []
    if f["company_key"] in t.avoid:
        out.append("company")
    aw = dict(zip(f["arch_ids"] or [], f["arch_w"] or []))
    if max((aw.get(a, 0.0) for a in t.arch), default=0.0) < ARCH_MIN:
        out.append("archetype")
    if f["level"] is not None and (f["level_conf"] or 0) >= 0.6:
        gap = int(f["level"]) - int(u["level"])
        if gap < t.level_lo or gap > t.level_hi:
            out.append("level")
    if t.remote_only and not f["remote"]:
        out.append("location")
    if t.needs_salary and not f["has_salary"]:
        out.append("pay")
    return out


def behave(t: Truth, u: dict, f: dict, rng) -> tuple[bool, str | None, str | None]:
    """-> (opened, reply text or None, intended label for parser bookkeeping)."""
    fl = failing(t, u, f)
    pick = lambda k: str(rng.choice(TEMPLATES[k]))   # noqa: E731
    if "company" in fl:
        if rng.random() < P_COMPANY_REPLY:
            return False, pick("company").format(c=f["company"]), "company"
        return False, None, None
    if not fl:
        if rng.random() < P_OPEN:
            return True, (pick("like") if rng.random() < P_LIKE_REPLY else None), "like"
        return False, None, None
    if rng.random() < P_NEG_REPLY:
        k = str(rng.choice(fl))
        return False, (pick(k) if rng.random() < P_SPECIFIC else pick("generic")), k
    return rng.random() < P_NOISE_OPEN, None, None


def oracle_profile(u: dict, t: Truth) -> dict:
    a = sorted(t.arch)
    return {**u, "arch_ids": a, "arch_w": [1.0 / len(a)] * len(a), "level_lo": t.level_lo, "level_hi": t.level_hi,
            "remote_only": t.remote_only, "hide_no_salary": t.needs_salary, "never_companies": list(t.avoid.values())}


def mix_l1(a_ids, a_w, b_ids, b_w) -> float:
    a, b = dict(zip(a_ids, a_w)), dict(zip(b_ids, b_w))
    return float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)))


# ---------------------------------------------------------------- loop
def run(n_users=300, days=8, seed=0, dev=True, with_text=False) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    pool_k = SHOW_K
    plugin, prof_mod, jobs = load_world(dev, pool_k)
    fb = import_module("ml.slices.onboard_user.feedback")
    parse_reply = import_module("ml.slices.reply.parse").parse_reply
    jf = {r["uid"]: r for r in jobs.iter_rows(named=True)}
    base = sample_users(n_users, seed, with_text, dev)
    t_load = time.perf_counter() - t0
    print(f"[sim] world loaded in {t_load:.1f}s: {len(jf):,} jobs, {len(base)} users")

    day0 = run_matcher(plugin, prof_mod, base, None, START.date().isoformat())
    truth = {u["user_id"]: make_truth(u, rng, day0[0].get(u["user_id"], [])[:SHOW_K], jf) for u in base}
    profiles = {arm: {u["user_id"]: (oracle_profile(u, truth[u["user_id"]]) if arm == "oracle" else dict(u))
                      for u in base} for arm in ARMS}
    seen = {arm: {u["user_id"]: set() for u in base} for arm in ARMS}
    hist_imp = {arm: [] for arm in ARMS}
    hist_rep = {arm: [] for arm in ARMS}
    curve = {arm: [] for arm in ARMS}
    parse_ok, parse_n = 0, 0
    mix0 = {u["user_id"]: (list(u["arch_ids"]), list(u["arch_w"])) for u in base}
    company_in_mix = {"attribution": 0, "naive": 0}
    company_l1 = {"attribution": 0.0, "naive": 0.0}
    for d in range(days):
        shown_at = START + timedelta(days=d)
        date = shown_at.date().isoformat()
        for arm in ARMS:
            ts = time.perf_counter()
            users = list(profiles[arm].values())
            shown_l, ranked = day0 if (d == 0 and arm != "oracle") else run_matcher(
                plugin, prof_mod, users, hist_imp[arm], date)
            rows_i, rows_r = [], []
            prec, per_persona, cov, prec_rank = [], {}, [], []
            avoid_shown, repeats = [], 0
            for u in users:
                uid_ = u["user_id"]
                t = truth[uid_]
                lst = ranked.get(uid_, [])
                prec_rank.append(sum(not failing(t, base_u(base, uid_), jf[j]) for j in lst[:SHOW_K]) / SHOW_K)
                show = shown_l.get(uid_, [])[:SHOW_K]
                repeats += sum(j in seen[arm][uid_] for j in show)      # must stay 0: the matcher filters them
                seen[arm][uid_].update(show)
                rel = [not failing(t, base_u(base, uid_), jf[j]) for j in show]
                p = sum(rel) / SHOW_K
                prec.append(p)
                cov.append(len(show) == SHOW_K)
                for tr in (t.persona,) + t.traits:
                    per_persona.setdefault(tr, []).append(p)
                    per_persona.setdefault("~" + tr, []).append(prec_rank[-1])
                avoid_shown.append(any(jf[j]["company_key"] in t.avoid for j in show))
                for pos, j in enumerate(show, 1):
                    opened, text, label = behave(t, base_u(base, uid_), jf[j], rng)
                    rows_i.append({"user_id": uid_, "uid": j, "position": pos, "shown_at": shown_at,
                                   "opened_at": shown_at + timedelta(hours=1) if opened else None, "reply": text})
                    if text:
                        pr = parse_reply(text, {"company": jf[j]["company"], "title": jf[j]["title"]})
                        rows_r.append({"user_id": uid_, "uid": j, "date": date, "intent": pr["intent"],
                                       "reason": pr["reason"], "company": pr["targets"]["company"], "raw": text})
                        if arm == "attribution":
                            want = {"like": ("like", "apply")}.get(label)
                            ok = (pr["intent"] in want) if want else (
                                pr["intent"] == "not_interested" and (
                                    pr["reason"] == {"archetype": "role"}.get(label, label)
                                    or (text in TEMPLATES["generic"] and pr["reason"] == "other")))
                            parse_ok += ok
                            parse_n += 1
            hist_imp[arm] += rows_i
            hist_rep[arm] += rows_r
            stat = {"day": d, "p@10": round(float(np.mean(prec)), 4),
                    "p@10_ranked": round(float(np.mean(prec_rank)), 4), "full10": round(float(np.mean(cov)), 3),
                    "avoided_company_shown": round(float(np.mean(avoid_shown)), 3), "repeats_shown": repeats,
                    "by_trait": {k: round(float(np.mean(v)), 4) for k, v in sorted(per_persona.items())
                                 if not k.startswith("~")},
                    "by_trait_ranked": {k[1:]: round(float(np.mean(v)), 4) for k, v in sorted(per_persona.items())
                                        if k.startswith("~")}}
            drift_users = [x for x in users if "drift" in truth[x["user_id"]].traits]
            if drift_users:
                stat["drift_arch_recovered"] = round(float(np.mean(
                    [int(x["arch_ids"][0]) in truth[x["user_id"]].arch for x in drift_users])), 3)
            co = [x for x in users if truth[x["user_id"]].persona == "company_only"]
            stat["company_only_mix_l1"] = round(float(np.mean(
                [mix_l1(x["arch_ids"], x["arch_w"], *mix0[x["user_id"]]) for x in co])), 4) if co else None
            stat["company_only_dominant_changed"] = round(float(np.mean(
                [int(x["arch_ids"][0]) != int(mix0[x["user_id"]][0][0]) for x in co])), 3) if co else None
            stat["avoided_blocked"] = round(float(np.mean(
                [all(k in {fb.company_key(c) for c in x["never_companies"] or []} for k in truth[x["user_id"]].avoid)
                 for x in users if truth[x["user_id"]].avoid])), 3)
            stat["wrong_block"] = round(float(np.mean(
                [any(fb.company_key(c) not in truth[x["user_id"]].avoid for c in x["never_companies"] or [])
                 for x in users])), 3)
            stat["remote_set"] = round(float(np.mean([bool(x["remote_only"]) for x in users
                                                      if "remote" in truth[x["user_id"]].traits] or [0])), 3)
            stat["remote_false_set"] = round(float(np.mean([bool(x["remote_only"]) for x in users
                                                            if not truth[x["user_id"]].remote_only] or [0])), 3)
            stat["level_narrowed"] = round(float(np.mean([x["level_hi"] <= 0 for x in users
                                                          if "level" in truth[x["user_id"]].traits] or [0])), 3)
            stat["hide_no_salary_set"] = round(float(np.mean([bool(x["hide_no_salary"]) for x in users
                                                              if "pay" in truth[x["user_id"]].traits] or [0])), 3)
            # feedback for tomorrow
            if arm in ("attribution", "naive"):
                pdf = pl.DataFrame([{k: x.get(k) for k in C.SCHEMAS["user_profiles"]} for x in users],
                                   schema=C.SCHEMAS["user_profiles"])
                imp = C.validate(pl.DataFrame(hist_imp[arm], schema_overrides={"opened_at": pl.Datetime("us")}),
                                 "impressions")
                rep = C.validate(pl.DataFrame(hist_rep[arm], schema=C.SCHEMAS["replies"]), "replies")
                logs = {}
                upd, att = fb.apply_feedback(pdf, imp, rep, None, since=shown_at,
                                             attribution=arm == "attribution", logs=logs, jf=jf)
                company_in_mix[arm] += sum(l.get("company_rejected_in_mix", 0) for l in logs.values())
                company_l1[arm] += sum(l.get("mix_l1_from_company", 0.0) for l in logs.values())
                stat["model_fitted_share"] = round(sum(l.get("model") == "fitted" for l in logs.values())
                                                   / max(len(logs), 1), 3)
                if arm == "attribution" and att.height:
                    stat["attribution_mix"] = {f"{'pos' if y else 'neg'}:{k}:{f}": n for y, k, f, n in
                                               att.group_by("y", "kind", "factor").len().sort("len", descending=True)
                                               .iter_rows()}
                for r in upd.iter_rows(named=True):
                    profiles[arm][r["user_id"]].update(r)
            stat["sec"] = round(time.perf_counter() - ts, 1)
            curve[arm].append(stat)
            print(f"[sim] day {d} {arm:11s} p@10 shown={stat['p@10']:.3f} ranked={stat['p@10_ranked']:.3f}"
                  f"  {stat['sec']}s")
    return {"note": "LOOP CHECK, NOT MATCH QUALITY: hidden preferences and the click model are assumed",
            "users": len(base), "days": days, "seed": seed, "pool_k": pool_k, "show_k": SHOW_K,
            "personas": {k: int(sum(1 for t in truth.values() if k == t.persona or k in t.traits))
                         for k in ("company_only", "mixed", "drift", "level", "remote", "pay", "company")},
            "c13_parse_acc_on_sim_templates": round(parse_ok / max(parse_n, 1), 3),
            "company_rejections_that_moved_user_mix": company_in_mix,
            "user_mix_l1_moved_by_company_rejections": {k: round(v, 3) for k, v in company_l1.items()},
            "curve": curve, "runtime_s": round(time.perf_counter() - t0, 1)}


_BASE_IDX: dict = {}


def base_u(base: list[dict], uid_: str) -> dict:
    """The user's ORIGINAL profile (level is fixed truth; feedback never changes `level`)."""
    if not _BASE_IDX or uid_ not in _BASE_IDX:
        _BASE_IDX.update({u["user_id"]: u for u in base})
    return _BASE_IDX[uid_]


def write_report(rep: dict, out: str):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
    lines = ["# Persona simulation on the real daily_match matcher (loop check, not match quality)", "",
             f"{rep['users']} synthetic users, {rep['days']} days, seed {rep['seed']}, personas {rep['personas']}.",
             f"C13 parse accuracy on the simulation's reply templates: {rep['c13_parse_acc_on_sim_templates']}.",
             f"Company rejections fed into user_mix: {rep['company_rejections_that_moved_user_mix']}; "
             f"summed user_mix L1 they caused: {rep['user_mix_l1_moved_by_company_rejections']}.", "",
             "p@10 ranked = top 10 of the profile's full ranking, already-shown jobs included (profile quality); "
             "p@10 shown = the matcher's 10 picks that day (it excludes jobs already shown and holds 1 exploration "
             "slot).", "",
             "| day | " + " | ".join(f"{a} ranked" for a in ARMS) + " | " + " | ".join(f"{a} shown" for a in ARMS)
             + " | drift recovered (attr / naive) | company-only mix L1 (attr / naive) |",
             "|" + "---|" * (2 * len(ARMS) + 3)]
    for d in range(rep["days"]):
        c = {a: rep["curve"][a][d] for a in ARMS}
        lines.append(f"| {d} | " + " | ".join(f"{c[a]['p@10_ranked']:.3f}" for a in ARMS) + " | "
                     + " | ".join(f"{c[a]['p@10']:.3f}" for a in ARMS) +
                     f" | {c['attribution'].get('drift_arch_recovered')} / {c['naive'].get('drift_arch_recovered')}"
                     f" | {c['attribution']['company_only_mix_l1']} / {c['naive']['company_only_mix_l1']} |")
    last = {a: rep["curve"][a][-1] for a in ARMS}
    lines += ["", "Last day, per trait (p@10 ranked):", "",
              "| trait | " + " | ".join(ARMS) + " |", "|" + "---|" * (len(ARMS) + 1)]
    for k in sorted(last["frozen"]["by_trait"]):
        lines.append(f"| {k} | " + " | ".join(f"{last[a]['by_trait_ranked'].get(k, float('nan')):.3f}" for a in ARMS)
                     + " |")
    lines += ["", "Last day, profile recovery (attribution / naive):", ""]
    for k in ("company_only_dominant_changed", "avoided_blocked", "wrong_block", "remote_set", "remote_false_set", "level_narrowed",
              "hide_no_salary_set", "avoided_company_shown"):
        lines.append(f"- {k}: {last['attribution'][k]} / {last['naive'][k]}")
    with open(out.replace(".json", ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
