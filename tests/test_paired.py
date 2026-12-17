"""Paired-comparison model: hand-checkable cases plus recovery of known effects."""

import numpy as np
import polars as pl
import pytest

from mla import paired


def frame(rows):
    return pl.DataFrame(rows, schema=list(paired.COLUMNS), orient="row")


def test_deck_only_matches_closed_form():
    # One deck pair, 30 wins in 40 for A: with a flat prior the MLE is logit(0.75).
    df = frame([("p", "q", "A", "B", 1.0)] * 30 + [("p", "q", "A", "B", 0.0)] * 10)
    m = paired.fit(df, sigma_pilot=0, sigma_deck=1e6)
    diff = m.deck_effects[m.decks["A"]] - m.deck_effects[m.decks["B"]]
    assert diff == pytest.approx(np.log(3), abs=1e-4)
    assert m.pilots == {}


def test_draws_count_half():
    df = frame([("p", "q", "A", "B", 0.5)] * 10)
    m = paired.fit(df, sigma_pilot=0)
    assert paired.predict(m, df) == pytest.approx(np.full(10, 0.5), abs=1e-6)


def test_unseen_pilot_and_deck_are_average():
    df = frame([("p", "q", "A", "B", 1.0)] * 5 + [("p", "q", "A", "B", 0.0)] * 5)
    m = paired.fit(df, sigma_pilot=0.5)
    new = frame([("new1", "new2", "Z", "Y", 1.0)])
    assert paired.predict(m, new) == pytest.approx([0.5])


def test_log_loss_coin_flip():
    assert paired.log_loss(np.full(4, 0.5), np.array([1, 0, 0.5, 1.0])) == pytest.approx(np.log(2))


def test_edge_pp():
    assert paired.edge_pp(0.0) == pytest.approx(0.0)
    assert paired.edge_pp(np.log(3)) == pytest.approx(25.0)


def test_shrinkage_pulls_thin_pilots_toward_zero():
    df = frame([("p", "q", "A", "A", 1.0)] * 3)
    loose = paired.fit(df, sigma_pilot=5.0)
    tight = paired.fit(df, sigma_pilot=0.2)
    assert abs(tight.pilot_effects[tight.pilots["p"]]) < abs(loose.pilot_effects[loose.pilots["p"]])


def test_recovers_known_effects():
    df, skill, strength = paired.simulate(
        n_pilots=300, n_decks=6, n_matches=20_000, sigma_pilot=0.5, deck_sd=0.3, seed=1
    )
    m = paired.fit(df, sigma_pilot=0.5)
    assert m.converged
    est_s = np.array([m.pilot_effects[m.pilots[f"p{k}"]] for k in range(300)])
    est_d = np.array([m.deck_effects[m.decks[f"d{k}"]] for k in range(6)])
    # Each simulated pilot plays one deck, so a deck's strength and its pilots' mean skill are
    # separated only by the prior: recovery is good, not perfect (r ~ 0.91 at this seed).
    assert np.corrcoef(est_d, strength)[0, 1] > 0.85
    assert np.corrcoef(est_s, skill)[0, 1] > 0.85
    assert np.std(est_s) < np.std(skill)


def test_pilot_model_beats_deck_only_out_of_sample():
    df, *_ = paired.simulate(
        n_pilots=200, n_decks=5, n_matches=12_000, sigma_pilot=0.6, deck_sd=0.2, seed=2
    )
    train, test = df[:10_000], df[10_000:]
    y = test["y"].to_numpy()
    deck_only = paired.log_loss(paired.predict(paired.fit(train, 0), test), y)
    with_pilots = paired.log_loss(paired.predict(paired.fit(train, 0.6), test), y)
    assert with_pilots < deck_only


def test_missing_columns():
    with pytest.raises(ValueError, match="missing"):
        paired.fit(pl.DataFrame({"pilot": ["a"]}), 0.5)


def test_split_keeps_groups_whole_and_is_seeded():
    df = pl.DataFrame({"t": [f"e{k // 5}" for k in range(500)], "v": range(500)})
    a = paired.split_by_group(df, "t")
    b = paired.split_by_group(df, "t")
    assert sum(p.height for p in a) == 500
    assert all(x["v"].to_list() == y["v"].to_list() for x, y in zip(a, b, strict=True))
    groups = [set(p["t"].to_list()) for p in a]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_split_falls_back_on_tiny_data():
    df = pl.DataFrame({"t": ["e1"] * 10, "v": range(10)})
    train, val, test = paired.split_by_group(df, "t")
    assert (train.height, val.height, test.height) == (7, 1, 2)


def rps(n_each: int, p: float) -> pl.DataFrame:
    """Rock-paper-scissors: equal decks, each beats the next with probability p."""
    rows = []
    for a, b in [("R", "S"), ("S", "P"), ("P", "R")]:
        wins = round(n_each * p)
        rows += [("x", "y", a, b, 1.0)] * wins + [("x", "y", a, b, 0.0)] * (n_each - wins)
    return frame(rows)


def test_pair_terms_capture_rock_paper_scissors():
    df = rps(400, 0.7)
    deck_only = paired.fit(df, 0)
    with_pairs = paired.fit(df, 0, sigma_pair=5.0)
    probe = frame([("x", "y", "R", "S", 1.0), ("x", "y", "S", "R", 0.0)])
    assert paired.predict(deck_only, probe) == pytest.approx([0.5, 0.5], abs=0.01)
    assert paired.predict(with_pairs, probe) == pytest.approx([0.7, 0.3], abs=0.01)


def test_pair_terms_are_antisymmetric_and_skip_mirrors():
    df = rps(100, 0.6)
    m = paired.fit(df, 0, sigma_pair=1.0)
    assert set(m.pairs) == {"P | R", "R | S", "P | S"}
    p = paired.predict(m, frame([("x", "y", "R", "S", 1.0), ("x", "y", "S", "R", 1.0)]))
    assert p.sum() == pytest.approx(1.0)
    mirror = paired.predict(m, frame([("x", "y", "R", "R", 1.0)]))
    assert mirror == pytest.approx([0.5])
    assert m.pair_frame().columns == ["deck_a", "deck_b", "pair_effect"]


def test_pair_terms_shrink_toward_deck_only():
    df = rps(50, 0.7)
    tight = paired.fit(df, 0, sigma_pair=0.01)
    probe = frame([("x", "y", "R", "S", 1.0)])
    assert paired.predict(tight, probe) == pytest.approx([0.5], abs=0.01)
