"""latte.goodmodel.ScoreModel: ridge on the 1-10 score, P(good) from cross-validated predicted scores."""

from __future__ import annotations

import numpy as np
import pytest

from latte.goodmodel import ScoreModel


def data(n_cups: int = 30, shots: int = 2, signal: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    q = rng.uniform(1, 10, n_cups)                       # each cup's true quality
    groups = np.repeat(np.arange(n_cups), shots)
    score = np.clip(np.round(q[groups] + rng.normal(0, 0.5, len(groups))), 1, 10)
    X = rng.normal(0, 1, (len(groups), 40))
    X[:, 0] += signal * (q[groups] - 5.5)                # one feature carries the quality
    return X, score, groups


def test_learns_the_score_and_ranks_good_higher():
    X, score, groups = data()
    m = ScoreModel(threshold=6, inner_folds=3, seed=1).fit(X, score, groups)
    assert m.alpha_ in m.alphas and not m.flat_
    s = m.predict_score(X)
    assert np.corrcoef(s, score)[0, 1] > 0.8
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(1), 1)
    assert np.all(np.diff(p[np.argsort(s), 1]) >= -1e-12)     # P(good) rises with the predicted score
    Xt, st, _ = data(seed=5)
    good = st >= 6
    assert m.predict_proba(Xt)[good, 1].mean() > m.predict_proba(Xt)[~good, 1].mean()


def test_no_signal_gives_a_flat_answer_or_a_weak_one():
    X, score, groups = data(signal=0.0, seed=3)
    m = ScoreModel(inner_folds=3, seed=0).fit(X, score, groups)
    p = m.predict_proba(X)[:, 1]
    assert (m.flat_ and np.allclose(p, 0.5)) or (not m.flat_ and p.std() < 0.25)


def test_needs_both_classes_and_is_deterministic():
    X, score, groups = data()
    with pytest.raises(ValueError, match="both good and not-good"):
        ScoreModel().fit(X, np.full(len(X), 8.0), groups)
    a = ScoreModel(seed=7).fit(X, score, groups).predict_proba(X)
    b = ScoreModel(seed=7).fit(X, score, groups).predict_proba(X)
    assert np.array_equal(a, b)
