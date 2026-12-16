"""Pipeline construction, data loading, training and evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

DEFAULT_CATEGORIES = ["comp.graphics", "rec.autos", "sci.med", "sci.space"]


def build_pipeline(max_features: int = 50_000, ngram_max: int = 2, C: float = 10.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True, ngram_range=(1, ngram_max), max_features=max_features,
                                  min_df=2, stop_words="english")),
        ("clf", _logreg(C)),
    ])


def _logreg(C: float) -> LogisticRegression:
    """Logistic regression with inverse regularisation C, across scikit-learn versions
    (1.10+ renamed C to alpha = 1/C)."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / C, max_iter=2000)
    return LogisticRegression(C=C, max_iter=2000)


def load_newsgroups(subset: str, categories: list[str] | None = None):
    """Load a 20 Newsgroups split (downloaded once by scikit-learn, then cached)."""
    data = fetch_20newsgroups(subset=subset, categories=categories or DEFAULT_CATEGORIES,
                              remove=("headers", "footers", "quotes"), shuffle=True, random_state=42)
    labels = [data.target_names[i] for i in data.target]
    return data.data, labels


@dataclass
class EvalResult:
    accuracy: float
    macro_f1: float
    report: str


def evaluate(model: Pipeline, texts, labels) -> EvalResult:
    preds = model.predict(texts)
    return EvalResult(
        accuracy=accuracy_score(labels, preds),
        macro_f1=f1_score(labels, preds, average="macro"),
        report=classification_report(labels, preds, digits=3),
    )


def save(model: Pipeline, path: str) -> None:
    joblib.dump(model, path)


def load(path: str) -> Pipeline:
    return joblib.load(path)
