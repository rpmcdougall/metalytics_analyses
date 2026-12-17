"""The metagame as a symmetric two-player zero-sum game.

``P[a, b]`` = probability that deck a beats deck b (P + P.T = 1, diagonal 0.5). The payoff
``A = P - 0.5`` is antisymmetric, so the game's value is 0 and a Nash equilibrium is a mix of
decks that no single deck beats on average: ``x @ A[:, b] >= 0`` for every b.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import optimize


def matrix(pairs: pl.DataFrame, decks: list[str], value: str, fill: float = 0.5) -> np.ndarray:
    """Square matrix from long rows (``archetype``, ``opponent_archetype``, ``value``).
    Missing pairs and the diagonal get ``fill`` (0.5 for win rates, 0 for counts)."""
    idx = {d: i for i, d in enumerate(decks)}
    p = np.full((len(decks), len(decks)), float(fill))
    for a, b, v in pairs.select("archetype", "opponent_archetype", value).iter_rows():
        if a in idx and b in idx and a != b:
            p[idx[a], idx[b]] = v
    return p


def nash(p: np.ndarray) -> tuple[np.ndarray, float]:
    """One Nash equilibrium mix and the game value (0 for a consistent P), by linear programming:
    maximise v subject to x @ (P - 0.5) >= v column-wise, sum(x) = 1, x >= 0."""
    n = p.shape[0]
    a = p - 0.5
    c = np.zeros(n + 1)
    c[-1] = -1.0  # maximise v
    a_ub = np.hstack([-a.T, np.ones((n, 1))])  # v - x @ a[:, b] <= 0
    a_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    res = optimize.linprog(
        c,
        A_ub=a_ub,
        b_ub=np.zeros(n),
        A_eq=a_eq,
        b_eq=[1.0],
        bounds=[(0, None)] * n + [(None, None)],
        method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)
    x = np.clip(res.x[:n], 0, None)
    return x / x.sum(), float(res.x[-1])


def expected_win_rate(p: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Each deck's expected win rate against a field mix (mirrors count 50%)."""
    return p @ field


def replicator(p: np.ndarray, x0: np.ndarray, steps: int, eta: float = 1.0) -> np.ndarray:
    """Discrete replicator dynamics: decks that beat the current field grow in proportion to
    their edge. Returns shares, shape (steps + 1, n). A toy model of players copying winners,
    not a forecast."""
    x = np.asarray(x0, dtype=float) / np.sum(x0)
    path = [x]
    for _ in range(steps):
        fitness = expected_win_rate(p, x)
        x = x * (1 + eta * (fitness - x @ fitness))
        x = np.clip(x, 0, None)
        x = x / x.sum()
        path.append(x)
    return np.array(path)


def sample_matrix(
    wins: np.ndarray, losses: np.ndarray, k: float, rng: np.random.Generator
) -> np.ndarray:
    """One posterior draw of P: each pair a < b gets Beta(wins + k/2, losses + k/2) (draws already
    split into wins and losses as halves), and P[b, a] = 1 - P[a, b]. ``k`` is the pipeline's
    prior_k (D22), so the posterior mean is its shrunk win rate."""
    n = wins.shape[0]
    p = np.full((n, n), 0.5)
    iu = np.triu_indices(n, 1)
    draw = rng.beta(wins[iu] + k / 2, losses[iu] + k / 2)
    p[iu] = draw
    p[(iu[1], iu[0])] = 1 - draw
    return p
