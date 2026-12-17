"""Deck matrix, embedding and cluster summaries on a tiny hand-built card pool."""

import numpy as np
import polars as pl
import pytest
from sklearn.cluster import KMeans

from mla import cluster


def long_rows():
    rows = []
    for k in range(6):  # burn decks
        rows += [(f"b{k}", "Burn", "lightning bolt", 4), (f"b{k}", "Burn", "goblin guide", 4)]
        rows += [(f"b{k}", "Burn", "mountain", 12)]
    for k in range(6):  # control decks; the last two unlabelled
        label = "Control" if k < 4 else "Unknown"
        rows += [(f"c{k}", label, "counterspell", 4), (f"c{k}", label, "island", 10)]
        rows += [(f"c{k}", label, "snapcaster mage", 3)]
    return pl.DataFrame(rows, schema=["deck_id", "archetype", "card_key", "copies"], orient="row")


def test_deck_matrix_caps_copies_and_keeps_order():
    m = cluster.deck_matrix(long_rows())
    assert m.decks["deck_id"].to_list()[:2] == ["b0", "b1"]
    assert m.counts.shape == (12, 6)
    assert m.counts.max() == 4  # 12 Mountains capped


def test_embedding_separates_archetypes():
    m = cluster.deck_matrix(long_rows())
    z = cluster.embed(m, dims=50)
    assert np.allclose(np.linalg.norm(z, axis=1), 1)
    labels = KMeans(2, n_init=4, random_state=0).fit_predict(z)
    assert len(set(labels[:6])) == 1 and len(set(labels[6:])) == 1 and labels[0] != labels[6]


def test_purity_and_mix():
    labels = pl.DataFrame(
        {"archetype": ["A", "A", "A", "B", "Unknown"], "cluster": [0, 0, 1, 1, 1]}
    )
    p = cluster.purity(labels).filter(pl.col("archetype") == "A").row(0, named=True)
    assert p["purity"] == pytest.approx(2 / 3) and p["clusters_10pct"] == 2
    mix = cluster.cluster_mix(labels).filter(pl.col("cluster") == 1).row(0, named=True)
    assert mix["size"] == 3 and mix["unknown_share"] == pytest.approx(1 / 3)


def test_signature_cards_finds_the_distinctive_card():
    m = cluster.deck_matrix(long_rows())
    control = np.array([d.startswith("c") for d in m.decks["deck_id"].to_list()])
    sig = cluster.signature_cards(m, control, n=1)
    assert sig["card"][0] in {"counterspell", "island", "snapcaster mage"}
    assert sig["play_rate"][0] == pytest.approx(1.0)
    assert sig["play_rate_overall"][0] == pytest.approx(0.5)
