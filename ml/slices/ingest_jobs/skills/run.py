"""C1 skill extraction over the corpus -> contract table `job_skills`.

    uv run python -m ml.slices.ingest_jobs.skills.run [--dev] [--workers N] [--rebuild-dict]

Builds skills_dict first if it is missing (or with --rebuild-dict), then matches title + description of every job
with ml.core.skill_matcher in a process pool over row chunks.

Output rows: one per (uid, skill_id, section), first occurrence kept.
- section: "title" for hits in the job title (char_pos then indexes the title), otherwise the heading-based guess
  from sections.py for the description (char_pos indexes the description).
"""
import argparse
import os
import threading
import time
from multiprocessing import Pool

import polars as pl

from ml.core import contracts
from ml.core.skill_matcher import SkillMatcher
from ml.slices.ingest_jobs.skills.sections import section_at, split_sections

CHUNK = 4000
COLS = ["uid", "skill_id", "surface", "section", "char_pos"]
_M: SkillMatcher | None = None


def _init(dict_path):
    global _M
    _M = SkillMatcher(pl.read_parquet(dict_path))


def extract_job(m: SkillMatcher, uid, title, desc):
    rows, seen = [], set()
    for sid, surf, pos in m.extract(title):
        if (sid, "title") not in seen:
            seen.add((sid, "title"))
            rows.append((uid, sid, surf, "title", pos))
    hits = m.extract(desc)
    if hits:
        starts, labels = split_sections(desc)
        for sid, surf, pos in hits:
            sec = section_at(starts, labels, pos)
            if (sid, sec) not in seen:
                seen.add((sid, sec))
                rows.append((uid, sid, surf, sec, pos))
    return rows


def _work(batch):
    uids, titles, descs = batch
    out = []
    for u, t, d in zip(uids, titles, descs):
        out.extend(extract_job(_M, u, t, d))
    # a typed frame per chunk keeps parent memory small on the 2.2M-job corpus
    return contracts.validate(pl.DataFrame(out, schema=COLS, orient="row"), "job_skills")


READ = 100_000  # ~one parquet row group per read; sliced into CHUNK-row batches in memory


def _batches(lf, n, sem):
    """Stream row chunks from parquet so the parent never holds the full corpus text (~7 GB on 2.2M jobs).
    `sem` bounds in-flight batches: Pool.imap drains its input eagerly, which would otherwise buffer the whole corpus."""
    for off in range(0, n, READ):
        big = lf.slice(off, READ).collect()
        for o in range(0, big.height, CHUNK):
            part = big.slice(o, CHUNK)
            sem.acquire()
            yield part["uid"].to_list(), part["title"].to_list(), part["description"].to_list()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--rebuild-dict", action="store_true")
    args = ap.parse_args()

    dict_path = contracts.path("skills_dict", dev=args.dev)
    if args.rebuild_dict or not os.path.exists(dict_path):
        from ml.slices.ingest_jobs.skills.build_dict import build
        contracts.write(build(), "skills_dict", dev=args.dev)

    t0 = time.time()
    lf = pl.scan_parquet(contracts.corpus_path(args.dev)).select("uid", "title", "description")
    n = lf.select(pl.len()).collect().item()
    print(f"{n} jobs, {args.workers} workers", flush=True)
    parts, n_rows = [], 0
    sem = threading.BoundedSemaphore(4 * args.workers)
    with Pool(args.workers, initializer=_init, initargs=(dict_path,)) as pool:
        for i, part in enumerate(pool.imap(_work, _batches(lf, n, sem), chunksize=1)):
            sem.release()
            parts.append(part)
            n_rows += part.height
            if i % 25 == 0:
                print(f"  chunk {i}: {n_rows} hits, {time.time() - t0:.0f}s", flush=True)
    out = pl.concat(parts)
    p = contracts.write(out, "job_skills", dev=args.dev)
    el = time.time() - t0
    n_jobs = out["uid"].n_unique()
    print(f"wrote {p}: {out.height} rows, {n_jobs}/{n} jobs with >=1 skill, {el:.0f}s "
          f"({n / el:.0f} jobs/s)")


if __name__ == "__main__":
    main()
