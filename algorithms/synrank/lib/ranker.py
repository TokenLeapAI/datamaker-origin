"""Lightweight SynRank stand-in for FastText: hashed word n-grams + logistic regression."""

from __future__ import annotations

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression


def truncate_tokens(text: str, max_tokens: int) -> str:
    toks = text.split()
    return " ".join(toks[:max_tokens])


class SynRanker:
    def __init__(self, ngram_max: int = 3) -> None:
        self.vectorizer = HashingVectorizer(
            analyzer="word",
            ngram_range=(1, ngram_max),
            n_features=2**12,
            alternate_sign=False,
            lowercase=True,
        )
        self.clf = LogisticRegression(max_iter=200, solver="liblinear")

    def fit(self, texts: list[str], labels: list[int]) -> None:
        x = self.vectorizer.transform(texts)
        self.clf.fit(x, labels)

    def score(self, texts: list[str]) -> list[float]:
        x = self.vectorizer.transform(texts)
        proba = self.clf.predict_proba(x)
        classes = list(self.clf.classes_)
        pos = classes.index(1) if 1 in classes else 0
        return [float(row[pos]) for row in proba]
