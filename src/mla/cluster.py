"""Decklists as vectors: build the deck x card matrix, embed it, and compare clusters to labels.

A deck is a bag of cards (mainboard copies, capped at 4 so basic lands don't dominate),
weighted like text with TF-IDF: a card every deck plays carries little information, a card only
one archetype plays carries a lot. Truncated SVD (latent semantic analysis) compresses that to a
few dozen dimensions, and rows are L2-normalised so k-means groups by cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class DeckMatrix:
    decks: pl.DataFrame  # one row per deck, in matrix row order: deck_id, archetype
    cards: list[str]  # matrix column order
    counts: sparse.csr_matrix  # copies, capped at 4


def deck_matrix(long: pl.DataFrame) -> DeckMatrix:
    """From long rows (``deck_id``, ``archetype``, ``card_key``, ``copies``)."""
    decks = long.select("deck_id", "archetype").unique(subset="deck_id", maintain_order=True)
    deck_ix = {d: i for i, d in enumerate(decks["deck_id"].to_list())}
    cards = sorted(long["card_key"].unique().to_list())
    card_ix = {c: i for i, c in enumerate(cards)}
    counts = sparse.csr_matrix(
        (
            np.minimum(long["copies"].to_numpy(), 4).astype(float),
            (
                [deck_ix[d] for d in long["deck_id"].to_list()],
                [card_ix[c] for c in long["card_key"].to_list()],
            ),
        ),
        shape=(len(deck_ix), len(cards)),
    )
    return DeckMatrix(decks=decks, cards=cards, counts=counts)


def embed(m: DeckMatrix, dims: int = 50, seed: int = 0) -> np.ndarray:
    """TF-IDF, truncated SVD, then unit-length rows. ``dims`` is capped for tiny inputs."""
    tfidf = TfidfTransformer().fit_transform(m.counts)
    dims = max(1, min(dims, min(tfidf.shape) - 1))
    return normalize(TruncatedSVD(dims, random_state=seed).fit_transform(tfidf))


def purity(labels: pl.DataFrame) -> pl.DataFrame:
    """Per label (``archetype``): decks, the share in its largest cluster, and how many clusters
    hold at least 10% of it. Low purity = the rules lump together decks that play differently."""
    ct = labels.group_by("archetype", "cluster").len()
    return (
        ct.group_by("archetype")
        .agg(
            decks=pl.col("len").sum(),
            purity=pl.col("len").max() / pl.col("len").sum(),
            clusters_10pct=(pl.col("len") >= 0.1 * pl.col("len").sum()).sum(),
        )
        .sort("purity")
    )


def cluster_mix(labels: pl.DataFrame) -> pl.DataFrame:
    """Per cluster: size, its most common label and that label's share, and the Unknown share."""
    ct = labels.group_by("cluster", "archetype").len()
    return (
        ct.group_by("cluster")
        .agg(
            size=pl.col("len").sum(),
            top_archetype=pl.col("archetype").sort_by("len", descending=True).first(),
            top_share=pl.col("len").max() / pl.col("len").sum(),
            unknown_share=pl.col("len").filter(pl.col("archetype") == "Unknown").sum()
            / pl.col("len").sum(),
        )
        .sort("size", descending=True)
    )


def signature_cards(m: DeckMatrix, members: np.ndarray, n: int = 8) -> pl.DataFrame:
    """Cards most over-represented in a set of decks: play rate inside minus play rate overall."""
    played = (m.counts > 0).astype(float)
    inside = np.asarray(played[members].mean(axis=0)).ravel()
    overall = np.asarray(played.mean(axis=0)).ravel()
    top = np.argsort(-(inside - overall))[:n]
    return pl.DataFrame(
        {
            "card": [m.cards[i] for i in top],
            "play_rate": inside[top],
            "play_rate_overall": overall[top],
        }
    )
