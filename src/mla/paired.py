"""Paired-comparison (Bradley-Terry) model with pilot and deck effects.

For a match between pilot i on deck a and pilot j on deck b:

    logit P(i wins) = (s_i - s_j) + (d_a - d_b)

s = pilot skill, d = deck strength, both on the log-odds scale. Draws count as half a win
(fractional outcome in the binomial likelihood).

Pilot effects get a Gaussian prior N(0, sigma_pilot^2): a random effect. The MAP estimate is
ridge-penalised logistic regression, so thin pilots are shrunk toward 0 (average). Deck effects
get a weak prior (sigma_deck, default 10) that only pins the overall level; only differences
between decks are identified.

sigma_pilot = 0 means "no pilot effects": the deck-only model.

Input frames have one row per match (not per seat) with columns:
``pilot, opponent, deck, opponent_deck, y`` where y is 1 / 0.5 / 0 for the first pilot.
Player keys stay in memory only; never display them (README rules).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import optimize, sparse

COLUMNS = ("pilot", "opponent", "deck", "opponent_deck", "y")


@dataclass(frozen=True)
class Fit:
    pilots: dict[str, int]
    decks: dict[str, int]
    pilot_effects: np.ndarray
    deck_effects: np.ndarray
    sigma_pilot: float
    converged: bool

    def deck_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {"deck": list(self.decks), "deck_effect": self.deck_effects[list(self.decks.values())]}
        )


def _index(values: pl.Series, index: dict[str, int]) -> np.ndarray:
    """Positions of ``values`` in ``index``; -1 where unseen."""
    return np.array([index.get(v, -1) for v in values.to_list()], dtype=np.int64)


def _signed(rows: int, cols: int, pos: np.ndarray, neg: np.ndarray) -> sparse.csr_matrix:
    """Sparse matrix with +1 at (r, pos[r]) and -1 at (r, neg[r]); -1 positions are skipped."""
    r = np.arange(rows)
    keep_p, keep_n = pos >= 0, neg >= 0
    data = np.concatenate([np.ones(keep_p.sum()), -np.ones(keep_n.sum())])
    ri = np.concatenate([r[keep_p], r[keep_n]])
    ci = np.concatenate([pos[keep_p], neg[keep_n]])
    return sparse.csr_matrix((data, (ri, ci)), shape=(rows, cols))


def design(df: pl.DataFrame, pilots: dict[str, int], decks: dict[str, int]) -> sparse.csr_matrix:
    """[pilot block | deck block] design matrix. Unseen pilots or decks contribute 0."""
    n = df.height
    xp = _signed(n, len(pilots), _index(df["pilot"], pilots), _index(df["opponent"], pilots))
    xd = _signed(n, len(decks), _index(df["deck"], decks), _index(df["opponent_deck"], decks))
    return sparse.hstack([xp, xd], format="csr")


def fit(df: pl.DataFrame, sigma_pilot: float, sigma_deck: float = 10.0) -> Fit:
    """MAP fit. ``sigma_pilot`` is the pilot random-effect SD (log-odds); 0 = deck only."""
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    with_pilots = sigma_pilot > 0
    pilot_names = (
        pl.concat([df["pilot"], df["opponent"]]).unique().sort().to_list() if with_pilots else []
    )
    deck_names = pl.concat([df["deck"], df["opponent_deck"]]).unique().sort().to_list()
    pilots = {p: i for i, p in enumerate(pilot_names)}
    decks = {d: i for i, d in enumerate(deck_names)}

    x = design(df, pilots, decks)
    y = df["y"].to_numpy().astype(float)
    n_p = len(pilots)
    prec = np.concatenate(
        [
            np.full(n_p, 1 / sigma_pilot**2 if with_pilots else 0.0),
            np.full(len(decks), 1 / sigma_deck**2),
        ]
    )

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = x @ theta
        # -loglik = sum log(1 + e^eta) - y * eta, computed stably
        nll = np.sum(np.logaddexp(0.0, eta) - y * eta)
        grad = x.T @ (_sigmoid(eta) - y)
        return nll + 0.5 * np.sum(prec * theta**2), grad + prec * theta

    res = optimize.minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "gtol": 1e-6},
    )
    return Fit(
        pilots=pilots,
        decks=decks,
        pilot_effects=res.x[:n_p],
        deck_effects=res.x[n_p:],
        sigma_pilot=sigma_pilot,
        converged=bool(res.success),
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * z))


def predict(model: Fit, df: pl.DataFrame) -> np.ndarray:
    """P(first pilot wins). Pilots or decks not seen in training count as average (0)."""
    x = design(df, model.pilots, model.decks)
    theta = np.concatenate([model.pilot_effects, model.deck_effects])
    return _sigmoid(x @ theta)


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Mean binomial log-loss; draws (y = 0.5) score both outcomes at half weight."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def edge_pp(logit: float | np.ndarray) -> float | np.ndarray:
    """A log-odds edge as win-rate points above 50% against an otherwise even opponent."""
    return 100 * (_sigmoid(np.asarray(logit, dtype=float)) - 0.5)


def simulate(
    n_pilots: int,
    n_decks: int,
    n_matches: int,
    sigma_pilot: float,
    deck_sd: float,
    seed: int = 0,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Synthetic matches with known effects, for recovery tests. Returns (df, skills, decks)."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, sigma_pilot, n_pilots)
    strength = rng.normal(0, deck_sd, n_decks)
    deck_of = rng.integers(0, n_decks, n_pilots)  # each pilot sticks to one deck
    i = rng.integers(0, n_pilots, n_matches)
    j = (i + rng.integers(1, n_pilots, n_matches)) % n_pilots  # never self
    eta = skill[i] - skill[j] + strength[deck_of[i]] - strength[deck_of[j]]
    y = (rng.random(n_matches) < _sigmoid(eta)).astype(float)
    df = pl.DataFrame(
        {
            "pilot": [f"p{k}" for k in i],
            "opponent": [f"p{k}" for k in j],
            "deck": [f"d{k}" for k in deck_of[i]],
            "opponent_deck": [f"d{k}" for k in deck_of[j]],
            "y": y,
        }
    )
    return df, skill, strength


def split_by_group(
    df: pl.DataFrame, key: str, train: float = 0.70, val: float = 0.15, seed: int = 7
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Random train / validation / test split that keeps each ``key`` group (e.g. a tournament)
    in one part, so no event leaks across parts. Seeded, so reruns give the same split.

    On tiny data (CI fixtures) a part can come out empty; then fall back to a row split.
    """
    groups = np.array(sorted(df[key].unique().to_list()))
    u = np.random.default_rng(seed).random(len(groups))
    part = np.where(u < train, "train", np.where(u < train + val, "val", "test"))
    labelled = df.join(pl.DataFrame({key: groups, "_part": part}), on=key)
    parts = tuple(
        labelled.filter(pl.col("_part") == p).drop("_part") for p in ("train", "val", "test")
    )
    if min(p.height for p in parts) == 0:
        i, j = int(df.height * train), int(df.height * (train + val))
        parts = (df[:i], df[i:j], df[j:])
    return parts
