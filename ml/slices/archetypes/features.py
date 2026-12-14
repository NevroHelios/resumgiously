"""Job -> feature rows for C6: a skill block (section-weighted TF x IDF) and a title-token block, each L2-normalised,
then mixed with weights that depend on how many skills the job has (few skills -> the title carries the row).

Title tokens are the fallback for the ~50% of jobs with < 3 dictionary skills (mostly non-English EURES / Trudvsem /
HRMOS postings): gender markers, level words and digits are dropped; CJK runs become character bigrams.
The same rules are written down in the saved model (cache/archetypes/) so onboard_user can rebuild user rows.
"""
import re

import numpy as np
import polars as pl
import scipy.sparse as sp

# C2-style section weights: a skill in the title or requirements says more than one in "about us" or benefits
SECTION_W = {"title": 3.0, "requirements": 2.0, "responsibilities": 1.5, "other": 1.0, "nice_to_have": 0.5,
             "about": 0.3, "benefits": 0.1}
MIN_SKILLS = 3          # below this a job is a "fallback" job: its archetype comes mostly from the title
TITLE_STOP = set("""
a an and the of for with to in at on by or as from via de la le les des du et el los las y para con en del da do dos
das der die das und für fur mit im am zum zur von bei auf och för med i på av til og en het van voor met op w z na
dla ze и в по на с для или job jobs m f d h w x o mwd mfd wmd mwx fmd hf gn all genders gender diverse divers in innen
remote hybrid onsite full part time fulltime parttime teilzeit vollzeit temps plein partiel temporary permanent contract
senior sr junior jr lead principal staff head chief entry level mid intern internship trainee ii iii iv i
new grad graduate experienced expert medior starter werkstudent werkstudentin praktikant praktikantin praktikum
""".split())
_GENDER = re.compile(r"(?i)\((?:[mwfdhxo]\s*/\s*){1,3}[mwfdhxo]\)|\b[mwfdh]\s*/\s*[mwfdhx](?:\s*/\s*[mwfdhx])?\b|"
                     r"\(all genders?\)|\(gn\)|\(o\)")
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def title_tokens(title: str | None) -> list[str]:
    if not title:
        return []
    t = _GENDER.sub(" ", title.lower())
    out = []
    for tok in _TOKEN.findall(t):
        if _CJK.search(tok):                       # Japanese / Chinese / Korean: no spaces -> char bigrams
            out += [tok[i:i + 2] for i in range(len(tok) - 1)] or [tok]
        elif len(tok) > 1 and tok not in TITLE_STOP:
            out.append(tok)
    return list(dict.fromkeys(out))                # set semantics, order kept


def block_weights(n_skills: np.ndarray):
    """(skill block weight, title block weight) per row. >= MIN_SKILLS skills: skills 1.0, title 0.5.
    Fewer: skills fade linearly, title 1.0."""
    n = n_skills.astype(np.float64)
    full = n >= MIN_SKILLS
    ws = np.where(full, 1.0, 0.6 * n / MIN_SKILLS)
    wt = np.where(full, 0.5, 1.0)
    return ws, wt


def skill_tf(job_skills: pl.DataFrame) -> pl.DataFrame:
    """(uid, skill_id, tf): max section weight per (job, skill)."""
    return (job_skills.select("uid", "skill_id", "section")
            .with_columns(tf=pl.col("section").replace_strict(SECTION_W, default=1.0, return_dtype=pl.Float32))
            .group_by("uid", "skill_id").agg(pl.col("tf").max()))


def l2_rows(m: sp.csr_matrix) -> sp.csr_matrix:
    n = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    n[n == 0] = 1.0
    return sp.diags(1.0 / n) @ m


class Vocab:
    """Skill + title-token vocabulary with IDF, fitted on the dev sample, then frozen for transform."""

    def __init__(self, skills, skill_idf, tokens, token_idf):
        self.skills, self.tokens = list(skills), list(tokens)
        self.skill_idx = {s: i for i, s in enumerate(self.skills)}
        self.tok_idx = {t: i for i, t in enumerate(self.tokens)}
        self.skill_idf = np.asarray(skill_idf, np.float32)
        self.token_idf = np.asarray(token_idf, np.float32)

    @property
    def n_features(self):
        return len(self.skills) + len(self.tokens)

    @classmethod
    def fit(cls, tf: pl.DataFrame, titles: pl.DataFrame, n_jobs: int, min_df_skill=5, min_df_tok=5, max_df=0.1):
        sdf = tf.group_by("skill_id").len().filter(pl.col("len") >= min_df_skill).sort("skill_id")
        # skills in > max_df of jobs (e.g. "communication") barely separate roles; keep them but the IDF is low
        skills, sdfv = sdf["skill_id"].to_list(), sdf["len"].to_numpy()
        tok = (titles.select(pl.col("tokens").explode()).drop_nulls().group_by("tokens").len()
               .filter((pl.col("len") >= min_df_tok) & (pl.col("len") <= max_df * n_jobs)).sort("tokens"))
        toks, tdfv = tok["tokens"].to_list(), tok["len"].to_numpy()
        idf = lambda d: np.log((1 + n_jobs) / (1 + d)) + 1
        return cls(skills, idf(sdfv), toks, idf(tdfv))

    def rows(self, uids: list, tf: pl.DataFrame, tokens: list[list[str]], n_skills: np.ndarray | None = None,
             skill_scale=1.0):
        """Feature matrix (len(uids) x n_features), rows L2-normalised. tf: (uid, skill_id, tf); tokens per uid."""
        pos = {u: i for i, u in enumerate(uids)}
        n = len(uids)
        t = tf.filter(pl.col("skill_id").is_in(self.skills))
        r = np.fromiter((pos[u] for u in t["uid"].to_list()), np.int64, t.height)
        c = np.fromiter((self.skill_idx[s] for s in t["skill_id"].to_list()), np.int64, t.height)
        v = t["tf"].to_numpy().astype(np.float32) * self.skill_idf[c]
        S = l2_rows(sp.csr_matrix((v, (r, c)), shape=(n, len(self.skills)), dtype=np.float32))
        tr, tc = [], []
        for i, toks in enumerate(tokens):
            for x in toks:
                j = self.tok_idx.get(x)
                if j is not None:
                    tr.append(i); tc.append(j)
        tc = np.asarray(tc, np.int64)
        T = l2_rows(sp.csr_matrix((self.token_idf[tc], (np.asarray(tr, np.int64), tc)),
                                  shape=(n, len(self.tokens)), dtype=np.float32))
        if n_skills is None:
            n_skills = np.bincount(r, minlength=n)
        ws, wt = block_weights(n_skills)
        X = sp.hstack([sp.diags(ws * skill_scale) @ S, sp.diags(wt) @ T], format="csr")
        return l2_rows(X).astype(np.float32), n_skills
