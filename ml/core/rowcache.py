"""Incremental per-key cache for derived columns: compute only keys never seen before, keep the rest from disk.

    out = by_key("level_rx", keys_df, compute, version)

`keys_df` holds the key column(s) (e.g. uid, or title); `compute(missing_keys_df)` returns the key columns plus the
derived columns for exactly those keys. Stored under features[/dev]/_cache/<name>.parquet with <name>.json holding
the version. Keys no longer present are dropped on write, so the file tracks the corpus.

`version` should come from code_version(fn, ...): a hash of the functions' source and of the module-level constants
they reference (regex patterns, keyword lists, dicts). Editing a function or its patterns changes the version and
recomputes that cache only; every other cache stays. Unchanged code + unchanged keys = nothing recomputed.
"""
import hashlib
import inspect
import json
import os
import re
import time

import polars as pl

_SKIP = {"CFG"}
_PLAIN = (str, int, float, bool, bytes, tuple, list, dict, set, frozenset, re.Pattern)


def _stable(v) -> str:
    """repr that does not depend on the process: sets / frozensets sorted (string hashing is randomised per process)."""
    if isinstance(v, re.Pattern):
        return f"re({v.pattern!r},{v.flags})"
    if isinstance(v, (set, frozenset)):
        return "{" + ",".join(sorted(_stable(x) for x in v)) + "}"
    if isinstance(v, dict):
        return "{" + ",".join(sorted(f"{_stable(k)}:{_stable(x)}" for k, x in v.items())) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_stable(x) for x in v) + "]"
    return repr(v)


def code_version(*fns, extra=None) -> str:
    """Hash of each function's source + repr of the plain module-level constants it names (one level deep)."""
    h = hashlib.sha1()
    for fn in fns:
        h.update(inspect.getsource(fn).encode())
        g = getattr(fn, "__globals__", {})
        for name in sorted(set(fn.__code__.co_names)):
            if name in _SKIP:                                     # whole config dicts: pass the keys a step uses as extra
                continue
            v = g.get(name)
            if isinstance(v, _PLAIN):
                h.update(f"{name}={_stable(v)}".encode())
            elif inspect.isfunction(v) and v.__module__ == fn.__module__:
                h.update(inspect.getsource(v).encode())          # helpers it calls in the same module
    if extra is not None:
        h.update(_stable(extra).encode())
    return h.hexdigest()[:16]


def cache_dir(dev=False) -> str:
    return os.path.join("features", "dev" if dev else "", "_cache")


def by_key(name: str, keys: pl.DataFrame, compute, version: str, dev=False, verbose=True) -> pl.DataFrame:
    kc = keys.columns
    keys = keys.unique()
    d = cache_dir(dev)
    os.makedirs(d, exist_ok=True)
    p, mp = os.path.join(d, f"{name}.parquet"), os.path.join(d, f"{name}.json")
    cached = None
    if os.path.exists(p) and os.path.exists(mp):
        try:
            if json.load(open(mp)).get("version") == version:
                cached = pl.read_parquet(p)
        except Exception:                                    # noqa: BLE001 - unreadable cache: recompute
            cached = None
    miss = keys if cached is None else keys.join(cached.select(kc), on=kc, how="anti", nulls_equal=True)
    if cached is not None and miss.height == 0:
        return cached
    t = time.perf_counter()
    new = compute(miss) if miss.height else None
    if verbose:
        print(f"[rowcache] {name}: computed {miss.height:,} new keys of {keys.height:,} "
              f"({time.perf_counter() - t:.1f}s){'' if cached is not None else ' (no valid cache)'}", flush=True)
    if new is not None:
        new = new.select(kc + [c for c in new.columns if c not in kc])
    if cached is None:
        out = new
    elif new is None:
        out = cached
    else:
        out = pl.concat([cached, new.cast(dict(cached.schema), strict=False)], how="vertical_relaxed")
    out = out.join(keys, on=kc, how="semi", nulls_equal=True)           # drop keys that left the corpus
    tmp = p + ".tmp"
    out.write_parquet(tmp, compression="zstd")
    os.replace(tmp, p)
    json.dump({"version": version, "rows": out.height, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, open(mp, "w"))
    return out
