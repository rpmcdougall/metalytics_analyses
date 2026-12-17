"""Game-theory helpers on small games with known answers."""

import numpy as np
import polars as pl
import pytest

from mla import games

RPS = np.array([[0.5, 0.7, 0.3], [0.3, 0.5, 0.7], [0.7, 0.3, 0.5]])


def test_matrix_fills_missing_with_half():
    rows = pl.DataFrame(
        {"archetype": ["A", "B", "A"], "opponent_archetype": ["B", "A", "Z"], "wr": [0.6, 0.4, 0.9]}
    )
    p = games.matrix(rows, ["A", "B", "C"], "wr")
    assert p.tolist() == [[0.5, 0.6, 0.5], [0.4, 0.5, 0.5], [0.5, 0.5, 0.5]]
    assert games.matrix(rows, ["A", "B"], "wr", fill=0).tolist() == [[0, 0.6], [0.4, 0]]


def test_nash_rock_paper_scissors_is_uniform():
    x, v = games.nash(RPS)
    assert x == pytest.approx([1 / 3] * 3, abs=1e-6)
    assert v == pytest.approx(0.0, abs=1e-9)


def test_nash_dominant_deck_is_pure():
    p = np.array([[0.5, 0.6, 0.6], [0.4, 0.5, 0.5], [0.4, 0.5, 0.5]])
    x, _ = games.nash(p)
    assert x == pytest.approx([1, 0, 0], abs=1e-6)


def test_nash_mix_is_unbeatable():
    rng = np.random.default_rng(3)
    upper = rng.uniform(0.3, 0.7, (6, 6))
    p = np.triu(upper, 1) + np.tril(1 - upper.T, -1) + np.eye(6) * 0.5
    x, _ = games.nash(p)
    assert np.all(x @ (p - 0.5) >= -1e-9)


def test_replicator_grows_the_dominant_deck_and_stays_on_simplex():
    p = np.array([[0.5, 0.6, 0.6], [0.4, 0.5, 0.5], [0.4, 0.5, 0.5]])
    path = games.replicator(p, [0.1, 0.45, 0.45], steps=200)
    assert path.sum(axis=1) == pytest.approx(np.ones(201))
    assert path[-1, 0] > 0.9


def test_sample_matrix_is_consistent_and_centred():
    wins = np.array([[0, 80, 50], [20, 0, 50], [50, 50, 0]], dtype=float)
    losses = wins.T.copy()
    draws = np.array(
        [games.sample_matrix(wins, losses, 10, np.random.default_rng(s)) for s in range(400)]
    )
    assert np.allclose(draws + draws.transpose(0, 2, 1), 1.0)
    assert draws[:, 0, 1].mean() == pytest.approx((80 + 5) / (100 + 10), abs=0.01)
