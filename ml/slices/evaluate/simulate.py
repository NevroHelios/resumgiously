"""Persona simulation stub (P1): does the C7 feedback loop recover a hidden preference?

THIS TESTS PLUMBING, NOT ACCURACY. The click model below is our own assumption, so recovering the hidden preference
only shows the update rule, the never-company list and the attribution split are wired correctly. Never quote these
numbers as match quality (ML_COMPONENTS: "the click model only returns its own assumptions").

World:  K archetypes, jobs with a peaked job_mix (Dirichlet) and a company.
User:   hidden preferred archetype + one hidden avoided company; starts from a flat, random user_mix (cold start).
Day:    show top 3 by cosine(user_mix, job_mix) (one slot explores a random job), never-companies filtered.
Clicks: p(open) = base + gain * job_mix[hidden_arch], 0 if the company is the avoided one.
Replies: avoided company -> "reject_company" with p_reply_company; otherwise unopened -> "reject_role" with p_reply_role.
Update (C7):  user_mix <- a*user_mix + b*mean(liked job_mix) - g*mean(role-rejected job_mix), clipped >= 0, renormalised.
              reject_company only adds to never_companies and must NOT move user_mix.

  uv run python -m ml.slices.evaluate.simulate [--users 200 --days 30 --seed 0]

REAL-MATCHER MODE (wave 3, `--matcher daily_match`): the same question end to end on the dev sample.
  uv run python -m ml.slices.evaluate.simulate --matcher daily_match --users 300 --days 8
- Users: N synthetic `syn:*` profiles (>= 2 archetypes) from features/user_profiles. Each gets a HIDDEN truth:
  persona "company_only" (25%: only 1-2 disliked companies) or "mixed" (each trait independently: archetype drift
  40% = the true archetype is the profile's 2nd one, level 30% = no stretch above own level, remote_only 20%,
  needs a listed salary 15%, disliked companies 60%). Disliked companies are drawn from the frozen day-0 top 10.
- Day: the real daily_match matcher (plugin.match_group on the dev index, BM25 + group/local lists, ANN off so the
  busy GPU is not touched) picks 10 jobs per user and they are shown. The matcher itself excludes jobs in the user's
  impressions of the last 30 days (plugin.set_context feeds it the simulated log) and fills 1 of the 10 with an
  exploration pick (2nd/3rd archetype or adjacent level).
- Behaviour (assumed, noisy): disliked company -> company reply 50%, else ignored. Relevant job -> opened 60%,
  then like/apply reply 35%. Irrelevant -> a reply 30% (60% names the failing factor, 40% generic "nah"), else a
  noise open 5%. Replies are TEXT (EN/Hinglish/DE templates) parsed by C13 reply.parse_reply, so parser misses
  propagate. Feedback: onboard_user.feedback.apply_feedback on the cumulative impressions + replies.
- Arms: frozen (no feedback), attribution (C7 + attribution), naive (every negative is a role rejection), oracle
  (hidden truth written into the profile: the ceiling of this matcher).
- precision@10 = share of the shown jobs that are relevant under the hidden truth (archetype loading >= 0.3 on a
  true archetype, level inside the true window for confident levels, remote if remote_only, salary if needed,
  company not disliked). Same caveat: the click model is ours, so this checks the loop, not match quality.
"""
import argparse
import json
from dataclasses import dataclass, field

import numpy as np


@dataclass
class World:
    job_mix: np.ndarray       # jobs x K
    company: np.ndarray       # jobs
    n_companies: int


@dataclass
class SimUser:
    hidden_arch: int
    avoid_company: int
    user_mix: np.ndarray
    never: set = field(default_factory=set)
    company_shown: list = field(default_factory=list)  # per day: avoided company shown?


def make_world(rng, k=12, n_jobs=3000, n_companies=40, conc=0.3) -> World:
    return World(rng.dirichlet(np.full(k, conc), size=n_jobs).astype(np.float32),
                 rng.integers(0, n_companies, n_jobs), n_companies)


def make_users(rng, world: World, n=200):
    k = world.job_mix.shape[1]
    return [SimUser(int(rng.integers(k)), int(rng.integers(world.n_companies)), rng.dirichlet(np.ones(k)))
            for _ in range(n)]


def show(world: World, u: SimUser, rng, n=3, explore=1):
    jm = world.job_mix
    s = jm @ u.user_mix / (np.linalg.norm(jm, axis=1) * np.linalg.norm(u.user_mix) + 1e-9)
    if u.never:
        s = np.where(np.isin(world.company, list(u.never)), -np.inf, s)
    picks = list(np.argsort(-s)[: n - explore])
    pool = np.flatnonzero(np.isfinite(s))
    while len(picks) < n:
        j = int(rng.choice(pool))
        if j not in picks:
            picks.append(j)
    return picks


def feedback_update(user_mix, liked, rejected, a=0.8, b=0.4, g=0.1):
    new = a * user_mix
    if len(liked):
        new = new + b * np.mean(liked, axis=0)
    if len(rejected):
        new = new - g * np.mean(rejected, axis=0)
    new = np.clip(new, 0, None)
    return new / new.sum() if new.sum() > 0 else user_mix


def simulate(users=200, days=30, seed=0, feedback=True, base=0.02, gain=0.9, p_reply_company=0.7,
             p_reply_role=0.3, **upd):
    rng = np.random.default_rng(seed)
    world = make_world(rng)
    us = make_users(rng, world, users)
    for _ in range(days):
        for u in us:
            picks = show(world, u, rng)
            u.company_shown.append(any(world.company[j] == u.avoid_company for j in picks))
            liked, rejected = [], []
            for j in picks:
                if world.company[j] == u.avoid_company:
                    if rng.random() < p_reply_company:
                        u.never.add(int(world.company[j]))  # company signal: never list only
                    continue
                if rng.random() < base + gain * world.job_mix[j, u.hidden_arch]:
                    liked.append(world.job_mix[j])
                elif rng.random() < p_reply_role:
                    rejected.append(world.job_mix[j])
            if feedback:
                u.user_mix = feedback_update(u.user_mix, liked, rejected, **upd)
    return world, us


def recovery(world: World, us) -> dict:
    """How well the hidden preferences were recovered (plumbing check)."""
    k = world.job_mix.shape[1]
    top1 = np.mean([np.argmax(u.user_mix) == u.hidden_arch for u in us])
    weight = np.mean([u.user_mix[u.hidden_arch] for u in us])
    blocked = np.mean([u.avoid_company in u.never for u in us])
    wrong_block = np.mean([len(u.never - {u.avoid_company}) > 0 for u in us])
    last = np.mean([u.company_shown[-1] for u in us]) if us[0].company_shown else float("nan")
    first = np.mean([u.company_shown[0] for u in us]) if us[0].company_shown else float("nan")
    return {"hidden_arch_top1": float(top1), "chance_top1": 1 / k, "hidden_arch_weight": float(weight),
            "avoided_company_blocked": float(blocked), "other_company_blocked": float(wrong_block),
            "avoided_company_shown_day1": float(first), "avoided_company_shown_last_day": float(last)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--matcher", choices=["stub", "daily_match"], default="stub")
    ap.add_argument("--out", default="ml/slices/evaluate/results/simulate_daily_match.json")
    a = ap.parse_args(argv)
    if a.matcher == "daily_match":
        from ml.slices.evaluate import simulate_real
        rep = simulate_real.run(a.users or 300, a.days or 8, a.seed)
        simulate_real.write_report(rep, a.out)
        return rep
    a.users, a.days = a.users or 200, a.days or 30
    out = {"note": "plumbing check only; the click model is assumed, so this is not an accuracy result",
           "feedback": recovery(*simulate(a.users, a.days, a.seed, feedback=True)),
           "no_feedback": recovery(*simulate(a.users, a.days, a.seed, feedback=False))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
