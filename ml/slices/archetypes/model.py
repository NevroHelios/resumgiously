"""C6b role archetypes: MiniBatchNMF on the job x (skills | title tokens) matrix, plus a frozen numpy transform so the
model fitted on a sample can be applied to the 2.2M corpus in chunks and to users (onboard_user re-implements the
same 15-line transform from the saved files; slices do not import each other).

Saved model (cache/archetypes/):
  model_<day>.npz   H (k x n_features, float32), skill_idf, token_idf
  model_<day>.json  skills, tokens (feature order), k, block-weight and tokenizer settings, transform settings
"""
import json
import os
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import MiniBatchNMF

from . import features as F

MODEL_DIR = "cache/archetypes"
N_ITER, EPS = 80, 1e-9
TOP_N, MIN_SHARE = 5, 0.05          # job_archetypes: up to 5 archetypes holding >= 5% of the job's mix


def fit_nmf(X, k, seed=0, fit_weights=None):
    """fit_weights scales rows at fit time only (high-filler jobs count less); transform uses unscaled rows."""
    Xf = sp.diags(fit_weights) @ X if fit_weights is not None else X
    m = MiniBatchNMF(n_components=k, init="nndsvda", batch_size=2048, max_iter=60, random_state=seed,
                     beta_loss="frobenius", alpha_H=0.0, alpha_W=0.0, tol=1e-4, max_no_improvement=10)
    m.fit(Xf)
    H = m.components_.astype(np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True) + EPS   # unit rows: W then reads as "how much of archetype a"
    return H


def transform(X, H, n_iter=N_ITER):
    """Multiplicative-update NNLS: min ||X - W H||_F, W >= 0, H fixed. X sparse (n x f), H (k x f) -> W (n x k)."""
    XHt = np.asarray((X @ H.T), dtype=np.float32)
    HHt = (H @ H.T).astype(np.float32)
    W = np.maximum(XHt, 0) + EPS
    for _ in range(n_iter):
        W *= XHt / (W @ HHt + EPS)
    W[XHt.max(axis=1) <= 0] = 0.0
    return W


def top_mix(W, top_n=TOP_N, min_share=MIN_SHARE):
    """Rows of W -> (ids list, weights list) of the top archetypes, weights renormalised to sum to 1."""
    tot = W.sum(axis=1, keepdims=True)
    S = np.divide(W, tot, out=np.zeros_like(W), where=tot > 0)
    order = np.argsort(-S, axis=1)[:, :top_n]
    vals = np.take_along_axis(S, order, axis=1)
    keep = vals >= min_share
    keep[:, 0] |= vals[:, 0] > 0                        # always keep the dominant one if the row is non-empty
    ids, ws = [], []
    for o, v, k in zip(order, vals, keep):
        vv = v[k]
        ids.append(o[k].tolist())
        ws.append((vv / vv.sum()).tolist() if vv.size else [])
    return ids, ws


# ---------------------------------------------------------------- model selection
def stability(H1, H2):
    """Mean cosine of Hungarian-matched archetypes between two fits (H rows are unit-norm)."""
    sim = H1 @ H2.T
    r, c = linear_sum_assignment(-sim)
    return float(sim[r, c].mean()), float(np.quantile(sim[r, c], 0.1))


def coherence(H, B, n_skill_feats, top=10):
    """Mean NPMI of the top-`top` skill features of each archetype, over the binary job x skill matrix B (csc).
    Archetypes with < 2 skill features among their top-20 features are scored on whatever skills they have (or skipped)."""
    n = B.shape[0]
    df = np.asarray(B.sum(axis=0)).ravel()
    out = []
    for h in H:
        sk = np.argsort(-h[:n_skill_feats])[:top]
        sk = sk[h[sk] > 0.02]
        if len(sk) < 2:
            continue
        sub = B[:, sk]
        co = (sub.T @ sub).toarray()
        vals = []
        for i in range(len(sk)):
            for j in range(i + 1, len(sk)):
                c = co[i, j]
                if c == 0:
                    vals.append(-1.0)
                else:
                    p_ij, p_i, p_j = c / n, df[sk[i]] / n, df[sk[j]] / n
                    vals.append(np.log(p_ij / (p_i * p_j)) / -np.log(p_ij) if p_ij < 1 else 1.0)
        out.append(np.mean(vals))
    return float(np.mean(out)) if out else float("nan"), len(out)


def title_purity(W, title_norm, top_jobs=50):
    """Per archetype: share of its top-loaded jobs whose (normalised) title equals the most common one; mean."""
    pur = []
    for a in range(W.shape[1]):
        idx = np.argsort(-W[:, a])[:top_jobs]
        idx = idx[W[idx, a] > 0]
        if len(idx) == 0:
            continue
        vc = pl.Series(title_norm[idx]).value_counts(sort=True)
        pur.append(vc["count"][0] / len(idx))
    return float(np.mean(pur))


# ---------------------------------------------------------------- save / load
def save(H, vocab: F.Vocab, k, day, meta=None, model_dir=MODEL_DIR):
    os.makedirs(model_dir, exist_ok=True)
    base = os.path.join(model_dir, f"model_{day}")
    np.savez_compressed(base + ".npz", H=H, skill_idf=vocab.skill_idf, token_idf=vocab.token_idf)
    spec = dict(k=int(k), skills=vocab.skills, tokens=vocab.tokens, day=day, created=time.strftime("%Y-%m-%d %H:%M"),
                section_w=F.SECTION_W, min_skills=F.MIN_SKILLS,
                block_weights="n_skills >= min_skills: skill 1.0, title 0.5; else skill 0.6*n/min_skills, title 1.0; "
                              "each block L2-normalised before weighting, row L2-normalised after",
                title_stop=sorted(F.TITLE_STOP), gender_re=F._GENDER.pattern, token_re=F._TOKEN.pattern,
                cjk_re=F._CJK.pattern, transform=dict(method="multiplicative-update NNLS", n_iter=N_ITER),
                top_n=TOP_N, min_share=MIN_SHARE, **(meta or {}))
    json.dump(spec, open(base + ".json", "w", encoding="utf-8"), ensure_ascii=False)
    return base


def load(day, model_dir=MODEL_DIR):
    base = os.path.join(model_dir, f"model_{day}")
    z = np.load(base + ".npz")
    spec = json.load(open(base + ".json", encoding="utf-8"))
    vocab = F.Vocab(spec["skills"], z["skill_idf"], spec["tokens"], z["token_idf"])
    return z["H"], vocab, spec
