"""Adapter for evaluate/load_test: time the real C9/C11 instead of the mock.

  uv run python -m ml.slices.evaluate.load_test --matcher ml.slices.daily_match.plugin:match_group --sample-groups 50

`set_context(impressions, date)` turns on the already-shown filter and seeds exploration (the persona simulation
uses it, so the matcher, not the simulation, decides what is never shown twice).
Accepts either `user_profiles` rows or the raw synthetic load rows (arch1, country 'UK', uint32 ids) and fills the
missing profile fields with defaults. Runs on the dev index unless context={"dev": False}.
"""
import threading

import polars as pl

from ml.core import contracts
from ml.slices.daily_match.jobs import normalize_country
from ml.slices.daily_match.match import Matcher

_STATE: dict = {}
_LOCK = threading.Lock()
DEFAULTS = {"stage": None, "skill_ids": [], "skill_w": [], "arch_w": [1.0], "target_text": None, "query_text": "",
            "remote_only": False, "hide_unpaid_trial": False, "hide_no_salary": False, "level_lo": -1, "level_hi": 1,
            "never_companies": []}


def setup(context: dict | None = None):
    with _LOCK:
        if not _STATE:
            _STATE["m"] = Matcher(dev=(context or {}).get("dev", True), verbose=False)


def _users(df: pl.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dicts():
        u = {**DEFAULTS, **{k: v for k, v in r.items() if v is not None}}
        u["user_id"] = str(r["user_id"])
        if not u.get("arch_ids"):
            a = r.get("target_arch") if r.get("target_arch") is not None else r.get("arch1")
            u["arch_ids"] = [a] if a is not None else []
        u["country"] = normalize_country(u.get("country")) or u.get("country")
        out.append(u)
    return out


def set_context(impressions: pl.DataFrame | None = None, date: str | None = None, window_days: int | None = None):
    """Already-shown filter + exploration seed for the next match_group calls (e.g. a simulated day).
    impressions: any rows with (user_id, uid, shown_at); only those in [date - window_days, date) are excluded,
    exactly as the nightly run reads its impression log. date: the match date (ISO), also the exploration seed."""
    if not _STATE:
        setup()
    from ml.slices.daily_match.impressions import in_window
    from ml.slices.daily_match.config import CFG
    m = _STATE["m"]
    days = CFG["shown_window_days"] if window_days is None else window_days
    shown = None
    if impressions is not None and impressions.height and days and date:
        shown = in_window(impressions.select("user_id", "uid", "shown_at"), date, days)
    m.set_shown(shown, date)


def match_group(group_key: str, users_df: pl.DataFrame, keep_all: bool = False):
    """-> matches frame; with keep_all also {user_id: full ranked frame (already-shown jobs included, flagged)}."""
    if not _STATE:
        setup()
    users = _users(users_df)
    _, rows, fulls, _ = _STATE["m"].match_group(group_key, users,
                                                keep_all_for={u["user_id"] for u in users} if keep_all else ())
    out = contracts.validate(pl.DataFrame(rows), "matches") if rows else pl.DataFrame(schema=contracts.SCHEMAS["matches"])
    return (out, fulls) if keep_all else out
