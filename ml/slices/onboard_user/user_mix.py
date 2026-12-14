"""C7 user_mix: a user's weighted skills (+ stated target as title words) -> archetype mix (arch_ids, arch_w).

Reads the C6 model saved by the archetypes slice (cache/archetypes/model_<day>.{npz,json}) and repeats its transform
here (slices exchange files, not imports):
  skill block  = skill_w x skill IDF over the model's skill features           (L2-normalised)
  title block  = token IDF of the target text, tokenised like job titles        (L2-normalised)
  row          = 1.0 x skill block + TARGET_W x title block, L2-normalised
  mix          = NNLS(row, H) by multiplicative updates, top archetypes >= MIN_SHARE, renormalised to 1
The target anchors the mix the same way the synthetic users do: TARGET_W is high (1.0), so a stated goal moves the
mix as much as the whole skill history.
If the model is missing, every function returns empty lists (daily_match then groups by query words).
"""
import json
import math
import os
import re

import numpy as np

from ml.core import contracts

MODEL_DIR = "cache/archetypes"
TARGET_W = 1.0
TOP_N, MIN_SHARE = 5, 0.08
# An archetype must be backed by >= MIN_SUPPORT of the user's features (skills or target words) that load on it
# (H >= SUPPORT_H). Stops one stray high-IDF mention (e.g. "SAP PM toolboxes" in one bullet) from pulling a whole
# narrow archetype into the mix.
MIN_SUPPORT, SUPPORT_H = 2, 0.05
# The stated target (or current title) anchors the dominant archetype, like the synthetic users' 0.5 target anchor:
# final share = (1 - TITLE_ANCHOR) * mix(skills + target) + TITLE_ANCHOR * mix(target title words only).
TITLE_ANCHOR = 0.5
GENERIC_IDF = 4.0
ANCHOR_STOP = {"roles", "role", "positions", "position", "opportunities", "open", "only", "remote", "jobs", "job",
               "or", "and", "in", "with"}
N_ITER, EPS = 200, 1e-9
_GENDER = re.compile(r"(?i)\((?:[mwfdhxo]\s*/\s*){1,3}[mwfdhxo]\)|\b[mwfdh]\s*/\s*[mwfdhx](?:\s*/\s*[mwfdhx])?\b|"
                     r"\(all genders?\)|\(gn\)|\(o\)")
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


class ArchModel:
    def __init__(self, day=contracts.DAY, model_dir=MODEL_DIR):
        base = os.path.join(model_dir, f"model_{day}")
        self.ok = os.path.exists(base + ".npz") and os.path.exists(base + ".json")
        if not self.ok:
            return
        z = np.load(base + ".npz")
        spec = json.load(open(base + ".json", encoding="utf-8"))
        self.H = z["H"].astype(np.float64)
        self.HHt = self.H @ self.H.T
        self.ns = len(spec["skills"])
        self.skill_idx = {s: i for i, s in enumerate(spec["skills"])}
        self.tok_idx = {t: self.ns + i for i, t in enumerate(spec["tokens"])}
        self.skill_idf, self.token_idf = z["skill_idf"], z["token_idf"]
        self.stop = set(spec["title_stop"])
        self.k = spec["k"]

    def tokens(self, text):
        out = []
        for tok in _TOKEN.findall(_GENDER.sub(" ", (text or "").lower())):
            if _CJK.search(tok):
                out += [tok[i:i + 2] for i in range(len(tok) - 1)] or [tok]
            elif len(tok) > 1 and tok not in self.stop:
                out.append(tok)
        return list(dict.fromkeys(out))

    def row(self, skill_ids, skill_w, target_text):
        x = np.zeros(self.H.shape[1])
        for s, w in zip(skill_ids or [], skill_w or []):
            j = self.skill_idx.get(s)
            if j is not None:
                x[j] = max(x[j], float(w) * self.skill_idf[j])
        for t in self.tokens(target_text):
            j = self.tok_idx.get(t)
            if j is not None:
                x[j] = self.token_idf[j - self.ns]
        sk, tt = x[:self.ns], x[self.ns:]
        ns_, nt_ = np.linalg.norm(sk), np.linalg.norm(tt)
        if ns_ > 0:
            sk /= ns_
        if nt_ > 0:
            tt *= TARGET_W / nt_
        n = np.linalg.norm(x)
        return x / n if n > 0 else x

    def weights(self, x):
        xh = self.H @ x
        if xh.max() <= 0:
            return np.zeros(self.k)
        w = np.maximum(xh, 0) + EPS
        for _ in range(N_ITER):
            w *= xh / (self.HHt @ w + EPS)
        return w

    def _share(self, x):
        w = self.weights(x)
        if w.sum() <= 0:
            return None
        on = (self.H >= SUPPORT_H) & (x > 0)[None, :]
        support = on[:, :self.ns].sum(axis=1) + MIN_SUPPORT * on[:, self.ns:].sum(axis=1)   # target words anchor
        if (w * (support >= MIN_SUPPORT)).sum() > 0:
            w = w * (support >= MIN_SUPPORT)
        return w / w.sum()

    def title_share(self, title_text):
        """Archetype shares from the stated role alone, trimmed to the archetypes >= MIN_SHARE; None if no title word
        is in the model. The role is the target up to its first "(" or ";" ("QA automation engineer / SDET roles
        (Selenium, ...); Krakow" -> "QA automation engineer / SDET roles"); statement words (roles, open, remote ...)
        and ubiquitous title words (idf < GENERIC_IDF: "engineer", whose H column is dominated by one generic
        engineering archetype) are dropped, so the specific role words decide."""
        if not title_text:
            return None
        x = np.zeros(self.H.shape[1])
        for t in self.tokens(re.split(r"[(;]", title_text, maxsplit=1)[0]):
            j = self.tok_idx.get(t)
            if j is None or t in ANCHOR_STOP:
                continue
            idf = self.token_idf[j - self.ns]
            if idf >= GENERIC_IDF:
                x[j] = idf
        if not x.any():
            return None
        x /= np.linalg.norm(x)
        s = self._share(x)
        if s is None:
            return None
        s = np.where(s >= MIN_SHARE, s, 0.0)
        return s / s.sum() if s.sum() > 0 else None

    def mix(self, skill_ids, skill_w, target_text, anchor_text=None):
        """-> (arch_ids, arch_w): top archetypes, weights summing to 1; ([], []) if nothing maps.
        anchor_text (default: target_text) is the stated target / current title. Its title-only mix gets
        TITLE_ANCHOR of the weight, so the role the user names stays dominant even when shared tooling (CI/CD,
        Docker, Jenkins on a QA automation resume) pulls the skill side toward another archetype."""
        if not self.ok:
            return [], []
        x = self.row(skill_ids, skill_w, target_text)
        s = self._share(x)
        t = self.title_share(anchor_text if anchor_text is not None else target_text)
        if s is None and t is None:
            return [], []
        if t is not None:
            s = t if s is None else (1 - TITLE_ANCHOR) * s + TITLE_ANCHOR * t
        order = np.argsort(-s)[:TOP_N]
        keep = [int(i) for i in order if s[i] >= MIN_SHARE] or [int(order[0])]
        tot = sum(s[i] for i in keep)
        return keep, [round(float(s[i] / tot), 4) for i in keep]


def entropy(ws):
    """Normalised entropy of a mix in [0, 1]; the C7 'flatness' check (generic user) reads this."""
    if len(ws) < 2:
        return 0.0
    return -sum(w * math.log(w) for w in ws if w > 0) / math.log(TOP_N)
