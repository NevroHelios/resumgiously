"""Pay estimate for jobs that state none: a quantile MLP on the GPU over the job embedding (multilingual-e5-small,
features/job_emb_<day>.npy) + country, level, work mode, source and role-graph nodes. Scope-only (job_emb_index).

Target: the posted pay TOP in annual USD (log), the number the matcher's floor compares with ("a job passes a floor
when its posted top reaches it"). Training rows: structured salary (corpus fields) and the description's stated pay
(job_pay_text). Gigs / unpaid / OTE-only rows are left out of training.

Split by company (hash) into train / calib / test so one company's ladder can't leak across. The calib split picks
the quantile the floor rule uses (precision first); the test split reports it.

uv run python -m ml.slices.ingest_jobs.salary.model [--day 2026-12-07] [--epochs 12]
  -> features/job_pay_est_<day>.parquet (uid, q05 .. q90 annual USD, for every in-scope job) + eval JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from ml.slices.daily_match import pay
from ml.slices.daily_match.jobs import normalize_country

QS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90]
N_COUNTRY, N_SOURCE, N_NODE = 80, 60, 300


def _hash01(s: str) -> float:
    return int(hashlib.md5((s or "").lower().encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def load(day: str) -> tuple[pl.DataFrame, np.ndarray]:
    idx = pl.read_parquet(f"features/job_emb_index_{day}.parquet", columns=["row", "uid"])
    c = (pl.scan_parquet(f"corpus/jobs_corpus_{day}.parquet")
         .select("uid", "source", "company", "country", "salary_min", "salary_max", "salary_currency", "title")
         .collect().join(idx, on="uid"))
    lo, hi = pay.annual_usd_cols(c["salary_min"], c["salary_max"], c["salary_currency"])
    c = c.with_columns(pl.Series("s_lo", lo, pl.Float64), pl.Series("s_hi", hi, pl.Float64))
    t = pl.read_parquet(f"features/job_pay_text_{day}.parquet", columns=["uid", "lo_usd", "hi_usd", "kind"])
    c = c.join(t, on="uid", how="left")
    lv = pl.read_parquet(f"features/job_level_{day}.parquet", columns=["uid", "level"])
    lo_ = pl.read_parquet(f"features/job_location_{day}.parquet", columns=["uid", "mode", "countries"])
    nd = pl.read_parquet("data/role_graph/job_nodes.parquet")
    c = c.join(lv, on="uid", how="left").join(lo_, on="uid", how="left").join(nd, on="uid", how="left")
    cc = [normalize_country(x) for x in c["country"].to_list()]
    c = c.with_columns(pl.Series("cc", [k or (l[0] if l else None) for k, l in zip(cc, c["countries"].to_list())],
                                 pl.String))
    # target: structured top, else the description's stated top (or its one stated end); gigs / OTE-only left out
    gig = c["title"].str.contains(r"(?i)\b(?:AI\s+train|freelance|annotat|rater|tutor\b|contributor|"
                                  r"per\s+task|labell?ing)")
    y = np.where(~np.isnan(c["s_hi"].to_numpy()), c["s_hi"].to_numpy(),
                 np.where(~np.isnan(c["hi_usd"].fill_null(np.nan).to_numpy()), c["hi_usd"].fill_null(np.nan).to_numpy(),
                          c["lo_usd"].fill_null(np.nan).to_numpy()))
    y = np.where(gig.to_numpy() | (c["kind"].fill_null("base") == "ote").to_numpy(), np.nan, y)
    y = np.where((y >= 3000) & (y <= 1_500_000), y, np.nan)
    c = c.with_columns(pl.Series("y", y), pl.Series("src_kind",
                       np.where(~np.isnan(c["s_hi"].to_numpy()), "field",
                                np.where(c["hi_usd"].is_not_null().to_numpy() | c["lo_usd"].is_not_null().to_numpy(),
                                         "text", "none"))))
    emb = np.load(f"features/job_emb_{day}.npy", mmap_mode="r")
    return c, emb


def vocab(col: list, n: int) -> dict:
    from collections import Counter
    return {k: i + 1 for i, (k, _) in enumerate(Counter(x for x in col if x).most_common(n))}


class Net(nn.Module):
    def __init__(self, d_emb, n_c, n_s, n_n):
        super().__init__()
        self.ce, self.se = nn.Embedding(n_c + 1, 16), nn.Embedding(n_s + 1, 12)
        self.body = nn.Sequential(nn.Linear(d_emb + 16 + 12 + 7 + 6 + n_n, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, len(QS)))

    def forward(self, e, ci, si, lv, md, nd):
        out = self.body(torch.cat([e, self.ce(ci), self.se(si), lv, md, nd], 1))
        # monotone quantiles: first + cumulative softplus gaps
        return torch.cat([out[:, :1], out[:, :1] + torch.cumsum(nn.functional.softplus(out[:, 1:]), 1)], 1)


def tensors(c: pl.DataFrame, emb: np.ndarray, voc: dict, dev):
    rows = c["row"].to_numpy()
    e = torch.tensor(np.asarray(emb[rows], np.float32), device=dev)
    ci = torch.tensor([voc["c"].get(x, 0) for x in c["cc"].to_list()], device=dev)
    si = torch.tensor([voc["s"].get(x, 0) for x in c["source"].to_list()], device=dev)
    lv = torch.nn.functional.one_hot(torch.tensor(c["level"].fill_null(2).clip(0, 6).to_numpy(), device=dev).long(), 7).float()
    modes = ["onsite", "hybrid", "remote_region", "remote_global", "unknown"]
    md = torch.nn.functional.one_hot(torch.tensor([modes.index(m) if m in modes else 4 for m in c["mode"].to_list()],
                                                  device=dev), 6).float()
    nd = torch.zeros(c.height, N_NODE, device=dev)
    for i, ns in enumerate(c["nodes"].to_list()):
        for n in ns or []:
            j = voc["n"].get(n)
            if j:
                nd[i, j - 1] = 1.0
    return e, ci, si, lv, md, nd


def pinball(pred, y):
    q = torch.tensor(QS, device=pred.device)
    d = y[:, None] - pred
    return torch.maximum(q * d, (q - 1) * d).mean()


def train(day: str, epochs: int) -> None:
    assert torch.cuda.is_available(), "GPU only"
    dev = torch.device("cuda")
    t0 = time.time()
    c, emb = load(day)
    c = c.with_columns(pl.Series("split", ["test" if h < 0.1 else "calib" if h < 0.2 else "train"
                                          for h in (_hash01(x) for x in c["company"].fill_null("").to_list())]))
    lab = c.filter(pl.col("y").is_not_nan())
    print(f"{c.height} jobs, {lab.height} labelled ({lab['src_kind'].value_counts().rows()}) {time.time() - t0:.0f}s")
    voc = {"c": vocab(c["cc"].to_list(), N_COUNTRY), "s": vocab(c["source"].to_list(), N_SOURCE),
           "n": vocab([n for ns in c["nodes"].to_list() for n in (ns or [])], N_NODE)}
    tr = lab.filter(pl.col("split") == "train")
    X = tensors(tr, emb, voc, dev)
    y = torch.tensor(np.log(tr["y"].to_numpy()), device=dev, dtype=torch.float32)
    mu = float(y.mean())
    net = Net(emb.shape[1], N_COUNTRY, N_SOURCE, N_NODE).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * math.ceil(len(y) / 4096))
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(y), device=dev)
        tot = 0.0
        for k in range(0, len(y), 4096):
            b = perm[k:k + 4096]
            loss = pinball(net(*(x[b] for x in X)) + mu, y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(b)
        print(f"epoch {ep + 1}: pinball {tot / len(y):.4f}")
    net.eval()
    preds = []
    with torch.no_grad():
        for k in range(0, c.height, 50000):
            part = c.slice(k, 50000)
            preds.append((net(*tensors(part, emb, voc, dev)) + mu).exp().cpu().numpy())
    P = np.concatenate(preds)
    out = c.select("uid", "split", "src_kind", "y", "cc", "level", "mode", "source").with_columns(
        *[pl.Series(f"q{int(q * 100):02d}", P[:, i].astype(np.float32)) for i, q in enumerate(QS)])
    out.write_parquet(f"cache/pay_est_eval_{day}.parquet")
    out.select("uid", *[f"q{int(q * 100):02d}" for q in QS]).write_parquet(f"features/job_pay_est_{day}.parquet")
    torch.save({"state": net.state_dict(), "voc": voc, "mu": mu, "qs": QS}, f"cache/pay_est_model_{day}.pt")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-12-07")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    train(a.day, a.epochs)
