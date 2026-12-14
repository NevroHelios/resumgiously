"""Convert the 1M synthetic LOAD users (code/gen_synthetic_users.py) to the user_profiles contract, fully vectorised.

- user_id "syn:<n>"; skills empty and query_text empty (load users have no resume text).
- user_mix: arch1..3 / w1..3 into lists, dominant first. A stated target_arch anchors the mix (C7 "stated target
  overrides history"): mix' = TARGET_ANCHOR * onehot(target) + (1 - TARGET_ANCHOR) * mix, duplicates merged.
- target_text "arch:<id>" when the user has a target, else null (the archetype id is all the generator has).
- C15 prefs and the C16 level window (offsets) come straight from the generator.
- countries_ok = [country]; exp_years, languages, open_to_relocate = null (the generator does not state them).
"""
import numpy as np
import polars as pl

TARGET_ANCHOR = 0.5


def anchored_mix(ids: np.ndarray, w: np.ndarray, target: np.ndarray):
    """ids (n,3) int with -1 for none, w (n,3), target (n,) with -1 for none -> ids (n,4), w (n,4) sorted desc."""
    n = ids.shape[0]
    has_t = target >= 0
    I = np.concatenate([target[:, None], ids], axis=1)
    W = np.concatenate([np.where(has_t, TARGET_ANCHOR, 0.0)[:, None],
                        w * np.where(has_t, 1 - TARGET_ANCHOR, 1.0)[:, None]], axis=1)
    for j in range(1, 4):                       # merge a mix archetype that equals the target into slot 0
        dup = has_t & (I[:, j] == I[:, 0])
        W[dup, 0] += W[dup, j]
        W[dup, j] = 0.0
    W[I < 0] = 0.0
    I[W <= 0] = -1
    order = np.argsort(-W, axis=1, kind="stable")
    rows = np.arange(n)[:, None]
    return I[rows, order], W[rows, order].astype(np.float32)


def convert(df: pl.DataFrame) -> pl.DataFrame:
    ids = np.stack([df[c].fill_null(-1).cast(pl.Int32).to_numpy() for c in ("arch1", "arch2", "arch3")], axis=1)
    w = np.stack([df[c].fill_null(0).cast(pl.Float64).to_numpy() for c in ("w1", "w2", "w3")], axis=1)
    w = np.where(ids >= 0, w, 0.0)
    target = df["target_arch"].fill_null(-1).cast(pl.Int32).to_numpy()
    I, W = anchored_mix(ids, w, target)
    # 2-D numpy -> Array -> List, then drop the empty slots (they sort to the end, so a filter keeps the order)
    arch_ids = pl.Series("arch_ids", I).arr.to_list().list.eval(pl.element().filter(pl.element() >= 0))
    arch_w = pl.Series("arch_w", W).arr.to_list().list.eval(pl.element().filter(pl.element() > 0))
    return df.select(
        user_id=pl.lit("syn:") + pl.col("user_id").cast(pl.String),
        stage="stage", engineering="engineering", country="country", level="level",
        skill_ids=pl.lit([], dtype=pl.List(pl.String)), skill_w=pl.lit([], dtype=pl.List(pl.Float32)),
        target_text=pl.when(pl.col("target_arch").is_not_null())
                      .then(pl.lit("arch:") + pl.col("target_arch").cast(pl.String)).otherwise(None),
        query_text=pl.lit(""),
        remote_only="remote_only", min_pay_pctile="min_pay_pctile", hide_unpaid_trial="hide_unpaid_trial",
        hide_no_salary="hide_no_salary", level_lo="level_lo", level_hi="level_hi",
        never_companies=pl.lit([], dtype=pl.List(pl.String)),
        # round-1 optional columns: the default onsite area is the home country; the generator states no languages,
        # experience years or relocation, so those stay null (unknown)
        countries_ok=pl.when(pl.col("country").is_not_null()).then(pl.concat_list(pl.col("country").cast(pl.String))),
    ).with_columns(arch_ids.cast(pl.List(pl.UInt16)), arch_w.cast(pl.List(pl.Float32)))
