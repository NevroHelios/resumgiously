"""C16 layer 3: a small classifier for titles the rules and overrides leave silent.

Trained on the high-confidence layer-1/2 labels of the same run (no LLM labels yet; C16 plans those as a later upgrade).
Features: TF-IDF of the *masked* title (seniority words cut out, so the model learns role nouns and context instead of
memorising "senior") as word 1-2grams + char 2-4grams, the source board and language as tokens, and word TF-IDF of the
first 1500 description chars. Multinomial logistic regression (fast, calibrated enough for a confidence column).

Label shift: training rows are titles WITH seniority words (skewed to senior/manager); the rows we predict are plain
titles (skewed to entry/mid). The class prior of the target rows is re-estimated with EM (Saerens et al. 2002) and the
predicted probabilities are re-weighted by it.
"""
from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

N_LEVELS = 7


def _texts(df: pl.DataFrame):
    title = (df["masked_title"].fill_null("") + " __src_" + df["source"].fill_null("na") + " __lang_" +
             df["language"].fill_null("na") + " __ats_" + df["ats_level"].fill_null("na")).to_list()
    desc = df["description"].fill_null("").str.slice(0, 1500).to_list()
    return title, desc


class LevelModel:
    def __init__(self, C: float = 2.0, em_prior: bool = True, seed: int = 0):
        self.C, self.em_prior, self.seed = C, em_prior, seed
        self.prior = None

    def fit(self, df: pl.DataFrame, y: np.ndarray, weight: np.ndarray | None = None):
        title, desc = _texts(df)
        self.v_tw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=150_000, sublinear_tf=True)
        self.v_tc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=150_000,
                                    sublinear_tf=True)
        self.v_d = TfidfVectorizer(min_df=5, max_df=0.5, max_features=100_000, sublinear_tf=True)
        X = sp.hstack([self.v_tw.fit_transform(title), self.v_tc.fit_transform(title),
                       0.5 * self.v_d.fit_transform(desc)]).tocsr()
        self.clf = LogisticRegression(C=self.C, max_iter=200, random_state=self.seed)
        with warnings.catch_warnings():   # capped at 200 lbfgs steps for runtime; not fully converged
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.clf.fit(X, y, sample_weight=weight)
        self.classes_ = self.clf.classes_
        self.train_prior = np.bincount(y, minlength=N_LEVELS)[self.classes_] / len(y)
        return self

    def _X(self, df):
        title, desc = _texts(df)
        return sp.hstack([self.v_tw.transform(title), self.v_tc.transform(title),
                          0.5 * self.v_d.transform(desc)]).tocsr()

    def predict_proba(self, df: pl.DataFrame, adapt: bool | None = None, chunk: int | None = None) -> np.ndarray:
        """(n, 7) probabilities over all levels (columns for levels unseen in training are 0).
        `chunk` featurises rows in slices to bound memory; the EM prior shift still runs over all rows at once."""
        step = chunk or max(1, df.height)
        p = np.vstack([self.clf.predict_proba(self._X(df.slice(i, step))) for i in range(0, max(1, df.height), step)])
        if (self.em_prior if adapt is None else adapt) and len(p) >= 50:
            p, self.prior = em_prior_shift(p, self.train_prior)
        out = np.zeros((len(p), N_LEVELS))
        out[:, self.classes_] = p
        return out


def em_prior_shift(p: np.ndarray, train_prior: np.ndarray, iters: int = 50, tol: float = 1e-6):
    """Saerens-Latinne-Decaestecker EM: re-estimate target class priors and adjust posteriors."""
    prior = train_prior.copy()
    for _ in range(iters):
        q = p * (prior / train_prior)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - prior).max() < tol:
            prior = new
            break
        prior = new
    q = p * (prior / train_prior)
    return q / q.sum(1, keepdims=True), prior
