"""C7 feedback update with implicit-signal attribution (P1). Pure functions; the CLI at the bottom is a thin wrapper.

Signals (one per shown job, from `impressions` + C13 `replies`):
  explicit  like / apply / more_like_this  -> positive, weight 1.0       not_interested (+reason) -> negative, weight 1.0
  implicit  opened                          -> positive, weight 0.5       shown, not opened, no reply -> negative, 0.15
  question -> weak positive (0.3); stop -> not a job signal.
Attribution (which factor explains a signal): per user, logistic regression over job factors
  archetype: arch_profile = user_mix . job_mix, arch_liked = (leave-one-out mean liked job_mix) . job_mix
  level:     level_up = max(job_level - user_level, 0) * conf, level_down = max(user_level - job_level, 0) * conf
  location:  onsite (job not remote), abroad (not remote and not in the user's country)
  pay:       no_salary
  company:   company_neg = earlier negatives on the same company (this user), capped at 3
fitted once the user has >= N_MIN signals with both classes, else hand-set PRIOR coefficients. A signal's factor is the
one whose summed contribution coef * (x - mean_x) is the most negative (negatives) / positive (positives), if beyond
MARGIN; else unexplained. An explicit reason from C13 (company, role->archetype, level, location, pay) overrides the
model; reason 'other' goes to the model.
Updates (only the attributed factor moves; C7):
  company   -> never_companies (explicit: at once; implicit: weighted count >= 2, i.e. 6 attributed skips, on the
               same company and no positive signal on it)
  archetype -> user_mix <- a*user_mix + b*mean(liked job_mix) - g*mean(archetype-rejected job_mix), clip >= 0, top 5
               >= MIN_SHARE, renormalised. Likes feed b whatever explains them; only archetype-attributed negatives
               feed g, so a company-only rejection never moves user_mix.
  level     -> level window: weighted count >= 2 of level rejections above the user's level -> level_hi shrinks below
               the lowest rejected gap (floor 0); below -> level_lo rises (ceiling 0)
  location  -> remote_only = True after weighted count >= 2 of location rejections of onsite/hybrid jobs, at least one
               of them an explicit reply (C15: hard filters are user-owned), and no explicit like of one
  pay       -> hide_no_salary = True after weighted count >= 2 of pay rejections of jobs without salary, at least one
               explicit (same C15 rule); pay
               rejections of jobs with a salary raise min_pay_pctile by 0.25 (max 0.75; daily_match ignores it yet)
`attribution=False` is the naive baseline: every negative is treated as a role rejection (the A/B in evaluate/simulate).

  uv run python -m ml.slices.onboard_user.feedback --dev      # impressions + replies -> updated user_profiles (dev)
"""
import argparse
import os
import re
from dataclasses import dataclass

import numpy as np
import polars as pl

from ml.core import contracts

FEATURES = ("arch_profile", "arch_liked", "level_up", "level_down", "onsite", "abroad", "no_salary", "company_neg")
FACTOR_OF = ("archetype", "archetype", "level", "level", "location", "location", "pay", "company")
FACTORS = ("company", "archetype", "level", "location", "pay")
PRIOR = np.array([2.0, 2.0, -1.0, -0.7, -0.3, -0.8, -0.3, -1.5])   # raw-unit coefficients before a user has data
N_MIN = 12          # signals needed (both classes present) before a per-user model is fitted
MARGIN = 0.25       # a factor must move the logit by more than this to explain a signal
REASON_FACTOR = {"company": "company", "role": "archetype", "level": "level", "location": "location", "pay": "pay"}
W = {"explicit_pos": 1.0, "open": 0.5, "question": 0.3, "explicit_neg": 1.0, "ignore": 0.15}
COUNT_W = {"explicit": 1.0, "implicit": 1 / 3}     # weights for the count rules (2 = two explicit or six implicit)
COUNT_MIN = 2.0 - 1e-6                             # count-rule threshold (float-safe)
ALPHA, BETA, GAMMA = 0.8, 0.4, 0.2
TOP_N, MIN_SHARE = 5, 0.05
LEVEL_CONF = 0.6
REMOTE_MODES = ("remote_global", "remote_region", "remote_unspecified")


# ---------------------------------------------------------------- inputs
def company_key(name) -> str:
    """Same normalisation as daily_match's company key (copied: slices do not import each other)."""
    s = re.sub(r"[^\w]+", " ", (name or "").lower())
    s = re.sub(r"\b(inc|llc|ltd|limited|gmbh|pvt|private|corp|corporation|co|plc|ag|sa|bv)\b", "", s)
    return re.sub(r"\s+", "", s)


def build_signals(impressions: pl.DataFrame, replies: pl.DataFrame | None) -> pl.DataFrame:
    """-> one row per (user_id, uid): y (1/0), w, kind (explicit | implicit), reason, company, shown_at.
    The latest reply to a job wins; a job with no reply is opened (weak +) or ignored (very weak -)."""
    imp = impressions.select("user_id", "uid", "shown_at", "opened_at").sort("shown_at").unique(
        ["user_id", "uid"], keep="last")
    if replies is not None and replies.height:
        rep = (replies.filter(pl.col("uid").is_not_null() & ~pl.col("intent").is_in(["stop", "other"]))
               .with_row_index("_o").sort("_o").unique(["user_id", "uid"], keep="last")
               .select("user_id", "uid", "intent", "reason", pl.col("company").alias("reply_company")))
        df = imp.join(rep, on=["user_id", "uid"], how="full", coalesce=True)
    else:
        df = imp.with_columns(pl.lit(None, pl.String).alias("intent"), pl.lit(None, pl.String).alias("reason"),
                              pl.lit(None, pl.String).alias("reply_company"))
    it = pl.col("intent")
    return df.with_columns(
        pl.when(it.is_in(["like", "apply", "more_like_this", "question"])).then(1)
        .when(it == "not_interested").then(0)
        .when(pl.col("opened_at").is_not_null()).then(1).otherwise(0).cast(pl.Int8).alias("y"),
        pl.when(it.is_in(["like", "apply", "more_like_this"])).then(W["explicit_pos"])
        .when(it == "question").then(W["question"])
        .when(it == "not_interested").then(W["explicit_neg"])
        .when(pl.col("opened_at").is_not_null()).then(W["open"]).otherwise(W["ignore"]).alias("w"),
        pl.when(it.is_in(["like", "apply", "more_like_this", "not_interested"])).then(pl.lit("explicit"))
        .otherwise(pl.lit("implicit")).alias("kind"),
        pl.when(it == "not_interested").then(pl.col("reason")).otherwise(None).alias("reason"),
    ).select("user_id", "uid", "y", "w", "kind", "reason", pl.col("reply_company").alias("company"), "shown_at")


def job_factors(dev=False, day=contracts.DAY) -> pl.DataFrame:
    """Per-job factor table from the contract tables + corpus: uid, company, company_key, arch_ids, arch_w, level,
    level_conf, remote, countries, has_salary. Missing upstream tables degrade to neutral values."""
    def maybe(t):
        p = contracts.path(t, day, dev)
        return pl.read_parquet(p) if os.path.exists(p) else None
    j = pl.read_parquet(contracts.corpus_path(dev), columns=["uid", "company", "salary_min", "salary_max"])
    j = j.select("uid", "company", (pl.col("salary_min").is_not_null() | pl.col("salary_max").is_not_null())
                 .alias("has_salary"))
    ja, jl, jloc = maybe("job_archetypes"), maybe("job_level"), maybe("job_location")
    j = j.join(ja.select("uid", "arch_ids", "arch_w"), on="uid", how="left") if ja is not None else j.with_columns(
        pl.lit([], pl.List(pl.UInt16)).alias("arch_ids"), pl.lit([], pl.List(pl.Float32)).alias("arch_w"))
    j = (j.join(jl.select("uid", "level", pl.col("confidence").alias("level_conf")), on="uid", how="left")
         if jl is not None else j.with_columns(pl.lit(None, pl.Int8).alias("level"),
                                               pl.lit(0.0).alias("level_conf")))
    j = (j.join(jloc.select("uid", "mode", "countries"), on="uid", how="left") if jloc is not None
         else j.with_columns(pl.lit("unknown").alias("mode"), pl.lit([], pl.List(pl.String)).alias("countries")))
    return j.with_columns(pl.col("company").map_elements(company_key, return_dtype=pl.String).alias("company_key"),
                          pl.col("mode").is_in(list(REMOTE_MODES)).fill_null(False).alias("remote"),
                          pl.col("level_conf").fill_null(0.0), pl.col("countries").fill_null([]),
                          pl.col("arch_ids").fill_null([]), pl.col("arch_w").fill_null([])
                          ).drop("mode")


def factor_map(factors: pl.DataFrame, uids=None) -> dict:
    f = factors if uids is None else factors.filter(pl.col("uid").is_in(list(set(uids))))
    return {r["uid"]: r for r in f.iter_rows(named=True)}


# ---------------------------------------------------------------- features + model
def mix_dict(ids, ws) -> dict:
    return {int(a): float(w) for a, w in zip(ids or [], ws or [])}


def _dot(a: dict, b: dict) -> float:
    return sum(w * b.get(k, 0.0) for k, w in a.items())


def user_features(profile: dict, sig: list[dict], jf: dict) -> np.ndarray:
    """X (n_signals x len(FEATURES)) for one user's signals, in the order given (oldest first)."""
    um = mix_dict(profile.get("arch_ids"), profile.get("arch_w"))
    lvl = profile.get("level") or 0
    country = profile.get("country")
    jm = [mix_dict(jf[s["uid"]]["arch_ids"], jf[s["uid"]]["arch_w"]) if s["uid"] in jf else {} for s in sig]
    liked = [i for i, s in enumerate(sig) if s["y"] == 1]
    tot = {}
    for i in liked:
        for k, v in jm[i].items():
            tot[k] = tot.get(k, 0.0) + v * sig[i]["w"]
    wl = sum(sig[i]["w"] for i in liked)
    X = np.zeros((len(sig), len(FEATURES)))
    neg_seen: dict[str, float] = {}
    for i, s in enumerate(sig):
        f = jf.get(s["uid"])
        if f is None:
            continue
        X[i, 0] = _dot(um, jm[i])
        own = sig[i]["w"] if s["y"] == 1 else 0.0           # leave-one-out liked centroid
        if wl - own > 1e-9:
            X[i, 1] = sum((tot.get(k, 0.0) - (v * own)) * v for k, v in jm[i].items()) / (wl - own)
        if f.get("level") is not None and (f.get("level_conf") or 0) >= LEVEL_CONF:
            gap = int(f["level"]) - lvl
            X[i, 2], X[i, 3] = max(gap, 0) * f["level_conf"], max(-gap, 0) * f["level_conf"]
        remote = bool(f.get("remote"))
        X[i, 4] = 0.0 if remote else 1.0
        cs = f.get("countries") or []
        X[i, 5] = 1.0 if (not remote and country and cs and country not in cs) else 0.0
        X[i, 6] = 0.0 if f.get("has_salary") else 1.0
        ck = f.get("company_key") or company_key(f.get("company"))
        X[i, 7] = min(neg_seen.get(ck, 0.0), 3.0)
        if s["y"] == 0:
            neg_seen[ck] = neg_seen.get(ck, 0.0) + (1.0 if s["kind"] == "explicit" else 1 / 3)
    return X


@dataclass
class UserModel:
    coef: np.ndarray        # raw-unit coefficients per FEATURE
    mean: np.ndarray        # per-feature mean over the user's signals (contribution baseline)
    fitted: bool


def fit_user_model(X: np.ndarray, y: np.ndarray, w: np.ndarray, n_min=N_MIN) -> UserModel:
    mean = X.mean(axis=0) if len(X) else np.zeros(len(FEATURES))
    if len(X) < n_min or len(set(y.tolist())) < 2:
        return UserModel(PRIOR.copy(), mean, False)
    from sklearn.linear_model import LogisticRegression
    sd = X.std(axis=0)
    live = sd > 1e-9
    coef = np.zeros(len(FEATURES))
    if live.any():
        Z = (X[:, live] - mean[live]) / sd[live]
        lr = LogisticRegression(C=0.5, max_iter=200)
        lr.fit(Z, y, sample_weight=w)
        coef[live] = lr.coef_[0] / sd[live]
    return UserModel(coef, mean, True)


def contributions(model: UserModel, X: np.ndarray) -> np.ndarray:
    """(n x len(FACTORS)) summed logit contribution of each factor, relative to the user's average shown job."""
    c = model.coef * (X - model.mean)
    out = np.zeros((len(X), len(FACTORS)))
    for j, f in enumerate(FACTOR_OF):
        out[:, FACTORS.index(f)] += c[:, j]
    return out


def attribute(model: UserModel, X: np.ndarray, sig: list[dict], margin=MARGIN) -> list[str | None]:
    """Factor that explains each signal (None = unexplained). Explicit C13 reasons override the model."""
    C = contributions(model, X)
    out = []
    for i, s in enumerate(sig):
        r = REASON_FACTOR.get(s.get("reason") or "")
        if s["kind"] == "explicit" and s["y"] == 0 and r:
            out.append(r)
            continue
        row = C[i] if s["y"] == 1 else -C[i]
        k = int(np.argmax(row))
        out.append(FACTORS[k] if row[k] > margin else None)
    return out


# ---------------------------------------------------------------- updates
def update_mix(arch_ids, arch_w, liked: list[tuple[dict, float]], rejected: list[tuple[dict, float]],
               a=ALPHA, b=BETA, g=GAMMA) -> tuple[list[int], list[float]]:
    """C7: a*user_mix + b*wmean(liked job_mix) - g*wmean(rejected job_mix); b and g scale with the evidence weight
    (min(1, sum w)), clip >= 0, top TOP_N >= MIN_SHARE, renormalised; unchanged without signals."""
    if not liked and not rejected:
        return list(arch_ids or []), list(arch_w or [])
    cur = mix_dict(arch_ids, arch_w)
    new = {k: a * v for k, v in cur.items()}
    for lst, coef in ((liked, b), (rejected, -g)):
        ws = sum(w for _, w in lst)
        if ws <= 0:
            continue
        eff = coef * min(1.0, ws)
        for m, w in lst:
            for k, v in m.items():
                new[k] = new.get(k, 0.0) + eff * v * w / ws
    new = {k: v for k, v in new.items() if v > 0}
    if not new:
        return list(arch_ids or []), list(arch_w or [])
    tot = sum(new.values())
    top = sorted(new.items(), key=lambda kv: -kv[1])[:TOP_N]
    keep = [(k, v / tot) for k, v in top if v / tot >= MIN_SHARE] or [top[0]]
    s = sum(v for _, v in keep)
    return [int(k) for k, _ in keep], [round(v / s, 4) for _, v in keep]


def update_profile(profile: dict, sig: list[dict], attr: list[str | None], jf: dict, X: np.ndarray,
                   new: np.ndarray, attribution=True) -> tuple[dict, dict]:
    """Apply C7 updates. user_mix moves only from the NEW signals; the count rules (company, level, location, pay)
    look at the whole history (they only ever set a flag or narrow a window, so re-applying is idempotent)."""
    p = dict(profile)
    log = {"liked": 0, "arch_rejected": 0, "company_rejected_in_mix": 0, "never_added": [], "level": None,
           "remote_only": False, "hide_no_salary": False}
    liked, rejected, rejected_noco = [], [], []
    for i, s in enumerate(sig):
        if not new[i] or s["uid"] not in jf:
            continue
        m = mix_dict(jf[s["uid"]]["arch_ids"], jf[s["uid"]]["arch_w"])
        if s["y"] == 1:
            liked.append((m, s["w"]))
            log["liked"] += 1
        elif (attr[i] == "archetype") if attribution else True:
            rejected.append((m, s["w"]))
            log["arch_rejected"] += 1
            log["company_rejected_in_mix"] += attr[i] == "company"
            if attr[i] != "company":
                rejected_noco.append((m, s["w"]))
    p["arch_ids"], p["arch_w"] = update_mix(p.get("arch_ids"), p.get("arch_w"), liked, rejected)
    # counterfactual: how far company rejections alone moved user_mix (0 by construction with attribution)
    cf = update_mix(profile.get("arch_ids"), profile.get("arch_w"), liked, rejected_noco)
    a_, b_ = dict(zip(p["arch_ids"], p["arch_w"])), dict(zip(*cf))
    log["mix_l1_from_company"] = round(sum(abs(a_.get(k, 0.0) - b_.get(k, 0.0)) for k in set(a_) | set(b_)), 4)
    if not attribution:          # naive baseline: explicit company replies still feed the never list
        attr = [("company" if s["kind"] == "explicit" and s.get("reason") == "company" else None) for s in sig]

    cnt = lambda s: COUNT_W[s["kind"]]   # noqa: E731
    # company
    nc = list(p.get("never_companies") or [])
    have = {company_key(c) for c in nc}
    co_w: dict[str, float] = {}
    co_name = {}
    for i, s in enumerate(sig):
        if attr[i] != "company" or s["y"] != 0 or s["uid"] not in jf:
            continue
        name = s.get("company") or jf[s["uid"]].get("company")
        k = company_key(name)
        co_w[k] = co_w.get(k, 0.0) + (2.0 if s["kind"] == "explicit" else cnt(s))
        co_name.setdefault(k, name)
    liked_co = {company_key(jf[s["uid"]].get("company")) for s in sig if s["y"] == 1 and s["uid"] in jf}
    for k, v in co_w.items():
        if v >= COUNT_MIN and k and k not in have and k not in liked_co:
            nc.append(co_name[k])
            have.add(k)
            log["never_added"].append(co_name[k])
    p["never_companies"] = nc
    # level
    up, down = [], []
    for i, s in enumerate(sig):
        if attr[i] == "level" and s["y"] == 0:
            if X[i, 2] > 0:
                up.append((X[i, 2] / max(jf[s["uid"]]["level_conf"], 1e-9), cnt(s)))
            elif X[i, 3] > 0:
                down.append((X[i, 3] / max(jf[s["uid"]]["level_conf"], 1e-9), cnt(s)))
    lo, hi = p.get("level_lo"), p.get("level_hi")
    lo = -1 if lo is None else int(lo)
    hi = 1 if hi is None else int(hi)
    if sum(w for _, w in up) >= COUNT_MIN:
        hi = max(0, min(hi, int(round(min(g for g, _ in up))) - 1))
    if sum(w for _, w in down) >= COUNT_MIN:
        lo = min(0, max(lo, -int(round(min(g for g, _ in down))) + 1))
    if (lo, hi) != (p.get("level_lo"), p.get("level_hi")):
        log["level"] = (lo, hi)
    p["level_lo"], p["level_hi"] = lo, max(hi, lo)
    # location and pay set C15 hard filters, which the user owns: at least one EXPLICIT reply must back them;
    # implicit attributions only add weight
    explicit = lambda i, s, r: s["kind"] == "explicit" and s.get("reason") == r   # noqa: E731
    loc_rows = [(i, s) for i, s in enumerate(sig) if attr[i] == "location" and s["y"] == 0 and X[i, 4] > 0]
    loc_w = sum(cnt(s) for _, s in loc_rows)
    onsite_like = any(s["kind"] == "explicit" and s["y"] == 1 and X[i, 4] > 0 for i, s in enumerate(sig))
    if (loc_w >= COUNT_MIN and any(explicit(i, s, "location") for i, s in loc_rows) and not onsite_like
            and not p.get("remote_only")):
        p["remote_only"] = True
        log["remote_only"] = True
    # pay
    pay_rows = [(i, s) for i, s in enumerate(sig) if attr[i] == "pay" and s["y"] == 0 and X[i, 6] > 0]
    pay_nosal = sum(cnt(s) for _, s in pay_rows) if any(explicit(i, s, "pay") for i, s in pay_rows) else 0.0
    pay_sal = sum(cnt(s) for i, s in enumerate(sig) if attr[i] == "pay" and s["y"] == 0 and X[i, 6] == 0
                  and new[i])
    if pay_nosal >= COUNT_MIN and not p.get("hide_no_salary"):
        p["hide_no_salary"] = True
        log["hide_no_salary"] = True
    if pay_sal >= 1.0:
        p["min_pay_pctile"] = min(0.75, (p.get("min_pay_pctile") or 0.0) + 0.25)
    return p, log


def feedback_user(profile: dict, sig: list[dict], jf: dict, new=None, attribution=True, n_min=N_MIN):
    """One user: signals (oldest first) -> (updated profile, per-signal attribution, log)."""
    if not sig:
        return dict(profile), [], {}
    new = np.ones(len(sig), bool) if new is None else np.asarray(new, bool)
    X = user_features(profile, sig, jf)
    y = np.array([s["y"] for s in sig])
    w = np.array([s["w"] for s in sig], float)
    model = fit_user_model(X, y, w, n_min)
    attr = attribute(model, X, sig)
    p, log = update_profile(profile, sig, attr, jf, X, new, attribution)
    log["model"] = "fitted" if model.fitted else "prior"
    return p, attr, log


def apply_feedback(profiles: pl.DataFrame, impressions: pl.DataFrame, replies: pl.DataFrame | None,
                   factors: pl.DataFrame, since=None, attribution=True, logs: dict | None = None,
                   jf: dict | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Batch: every user with signals. `since` (datetime): only signals shown at/after it move user_mix.
    `logs` (optional dict) receives user_id -> update log; `jf` a prebuilt factor_map (saves the lookup).
    -> (updated user_profiles, attribution table user_id, uid, y, kind, reason, factor)."""
    sig = build_signals(impressions, replies).sort("shown_at")
    jf = jf if jf is not None else factor_map(factors, sig["uid"].to_list())
    by_user = {u[0]: g.to_dicts() for u, g in sig.group_by("user_id", maintain_order=True)}
    out, arows = [], []
    for prof in profiles.iter_rows(named=True):
        s = by_user.get(prof["user_id"], [])
        if not s:
            out.append(prof)
            continue
        new = [since is None or (x["shown_at"] is not None and x["shown_at"] >= since) for x in s]
        p, attr, log = feedback_user(prof, s, jf, new, attribution)
        out.append(p)
        if logs is not None:
            logs[prof["user_id"]] = log
        arows += [{"user_id": prof["user_id"], "uid": x["uid"], "y": x["y"], "kind": x["kind"], "reason": x["reason"],
                   "factor": a} for x, a in zip(s, attr)]
    upd = pl.DataFrame(out, schema=profiles.schema)
    att = pl.DataFrame(arows, schema={"user_id": pl.String, "uid": pl.String, "y": pl.Int8, "kind": pl.String,
                                      "reason": pl.String, "factor": pl.String})
    return upd, att


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--day", default=contracts.DAY)
    ap.add_argument("--dry-run", action="store_true", help="print the changes, do not write user_profiles")
    a = ap.parse_args(argv)
    prof = contracts.read("user_profiles", a.day, a.dev, lazy=False)
    imp = contracts.read("impressions", a.day, a.dev, lazy=False)
    rp = contracts.path("replies", a.day, a.dev)
    rep = pl.read_parquet(rp) if os.path.exists(rp) else None
    upd, att = apply_feedback(prof, imp, rep, job_factors(a.dev, a.day))
    print(att.group_by("y", "kind", "factor").len().sort("len", descending=True))
    changed = upd.join(prof, on="user_id", suffix="_old").filter(
        (pl.col("arch_w") != pl.col("arch_w_old")) | (pl.col("never_companies") != pl.col("never_companies_old"))
        | (pl.col("level_hi") != pl.col("level_hi_old")) | (pl.col("remote_only") != pl.col("remote_only_old")))
    print(f"[feedback] {changed.height} of {upd.height} profiles changed")
    if not a.dry_run:
        print("[feedback] wrote", contracts.write(upd, "user_profiles", a.day, a.dev))


if __name__ == "__main__":
    main()
