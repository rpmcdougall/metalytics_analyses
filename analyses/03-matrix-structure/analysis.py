import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from mla import db, paired, viz

    viz.use_theme()
    con = db.connect()
    return alt, con, db, mo, np, paired, pl, viz


@app.cell
def _(mo):
    mo.md(r"""
    # Is the matchup matrix just one strength number per deck?

    The sleeper idea assumes matchups matter: a fringe deck can be well placed because it beats
    the *specific* decks everyone plays. If every result were explained by one strength per deck
    (Bradley-Terry), there'd be no such thing as a good matchup, only good decks.

    **Models**, compared on log-loss for whole held-out tournaments:

    | model | log-odds that A beats B |
    |---|---|
    | deck only (Bradley-Terry) | $d_A - d_B$ |
    | pipeline (D22) | per-pair win rate shrunk toward 50% by `prior_k` pseudo-matches |
    | deck + pairs | $d_A - d_B + g_{AB}$, with $g_{AB} = -g_{BA} \sim \mathcal{N}(0, \sigma_g^2)$ |
    | deck + pairs + pilots | the above plus $s_i - s_j$ (analysis 02) |

    $g_{AB}$ is the part of a matchup that deck strength can't explain: rock-paper-scissors
    structure. $\sigma_g$ is chosen on validation, like $\sigma_p$ in analysis 02.
    """)
    return


@app.cell
def _(con, db):
    # One row per match, Unknown decks excluded (as in marts.matchup_matrix). Player keys stay
    # in memory for the pilot model only.
    matches = db.q_private(
        con,
        """
        select
            tournament_id,
            player_key         as pilot,
            opponent_key       as opponent,
            archetype          as deck,
            opponent_archetype as opponent_deck,
            (case result when 'W' then 1.0 when 'D' then 0.5 else 0.0 end)::double as y
        from intermediate.int_archetype_matches
        where player_key < opponent_key
          and archetype <> 'Unknown'
          and opponent_archetype <> 'Unknown'
        """,
    )
    prior_k = float(
        db.q(con, "select coalesce(any_value(prior_k), 0) as k from marts.matchup_matrix")["k"][0]
    )
    return matches, prior_k


@app.cell
def _(matches, paired):
    train, val, test = paired.split_by_group(matches, "tournament_id")
    SIGMA_PILOT = 0.3  # chosen in analysis 02
    return SIGMA_PILOT, test, train, val


@app.cell
def _(SIGMA_PILOT, paired, pl, train, val):
    SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    y_val = val["y"].to_numpy()
    grid = pl.DataFrame(
        [
            {
                "pilots": label,
                "sigma_pair": s,
                "val_log_loss": paired.log_loss(
                    paired.predict(paired.fit(train, sp, sigma_pair=s), val), y_val
                ),
            }
            for label, sp in [("no", 0.0), ("yes", SIGMA_PILOT)]
            for s in SIGMAS
        ]
    )
    best_pair = float(grid.filter(pl.col("pilots") == "no").sort("val_log_loss")["sigma_pair"][0])
    return best_pair, grid


@app.cell
def _(alt, best_pair, grid, viz):
    alt.Chart(grid).mark_line(point=True).encode(
        x=alt.X("sigma_pair:Q", title="Pair-effect SD, σg (log-odds)"),
        y=alt.Y("val_log_loss:Q", title="Validation log-loss", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "pilots:N",
            title="Pilot skill",
            scale=alt.Scale(domain=["no", "yes"], range=[viz.MUTED, viz.ACCENT]),
        ),
    ).properties(
        title=alt.Title(
            "Do matchups carry information beyond deck strength?",
            subtitle=f"σg = 0 is one number per deck. Best without pilots: σg = {best_pair}.",
        )
    )
    return


@app.cell
def _(pl):
    def shrink_to_half(train: pl.DataFrame, df: pl.DataFrame, k: float):
        """The pipeline's D22 estimator, refit on training matches only: per directed pair,
        (wins + 0.5 k) / (matches + k). Unseen pairs and mirrors predict 50%."""
        seats = pl.concat(
            [
                train.select("deck", "opponent_deck", "y"),
                train.select(deck="opponent_deck", opponent_deck="deck", y=1 - pl.col("y")),
            ]
        ).filter(pl.col("deck") != pl.col("opponent_deck"))
        cells = seats.group_by("deck", "opponent_deck").agg(w=pl.col("y").sum(), n=pl.len())
        out = df.join(cells, on=["deck", "opponent_deck"], how="left", maintain_order="left")
        return (
            out.select(((pl.col("w") + 0.5 * k) / (pl.col("n") + k)).fill_null(0.5))
            .to_series()
            .to_numpy()
        )

    return (shrink_to_half,)


@app.cell
def _(
    SIGMA_PILOT,
    best_pair,
    mo,
    np,
    paired,
    pl,
    prior_k,
    shrink_to_half,
    test,
    train,
    val,
):
    train_val = pl.concat([train, val])
    y_test = test["y"].to_numpy()
    rows = [
        ("coin flip", np.full(test.height, 0.5)),
        ("deck only (Bradley-Terry)", paired.predict(paired.fit(train_val, 0.0), test)),
        (f"pipeline: shrink to 50% (k = {prior_k:.1f})", shrink_to_half(train_val, test, prior_k)),
        (
            f"deck + pairs (σg = {best_pair})",
            paired.predict(paired.fit(train_val, 0.0, sigma_pair=best_pair), test),
        ),
        (
            f"deck + pairs + pilots (σp = {SIGMA_PILOT})",
            paired.predict(paired.fit(train_val, SIGMA_PILOT, sigma_pair=best_pair), test),
        ),
    ]
    scores = pl.DataFrame(
        {
            "model": [r[0] for r in rows],
            "test_log_loss": [paired.log_loss(p, y_test) for _, p in rows],
        }
    )
    mo.vstack(
        [
            mo.md(f"### Held-out tournaments ({test.height:,} matches; lower is better)"),
            scores,
        ]
    )
    return


@app.cell
def _(matches, paired, pl):
    # Goodness of fit of the deck-only model on every pair cell: if one number per deck were
    # enough, sum((observed - expected)^2 / variance) would be about the number of cells.
    # Clustering by pilot also inflates it, so read a ratio near 1 as "no structure" and a large
    # ratio as "structure or dependence"; the held-out test above separates the two.
    bt = paired.fit(matches, 0.0)
    non_mirror = matches.filter(pl.col("deck") != pl.col("opponent_deck"))
    key, sign = paired.pair_keys(non_mirror)
    first_is_a = pl.Series(sign) > 0
    p_first = pl.Series(paired.predict(bt, non_mirror))
    cell_rows = non_mirror.with_columns(
        key=key,
        y_a=pl.when(first_is_a).then(pl.col("y")).otherwise(1 - pl.col("y")),
        p_a=pl.when(first_is_a).then(p_first).otherwise(1 - p_first),
    )
    cells = cell_rows.group_by("key").agg(
        n=pl.len(),
        observed=pl.col("y_a").sum(),
        expected=pl.col("p_a").sum(),
        variance=(pl.col("p_a") * (1 - pl.col("p_a"))).sum(),
    )
    gof = pl.DataFrame(
        [
            {
                "min_matches": mn,
                "cells": c.height,
                "chi_square": float(((c["observed"] - c["expected"]) ** 2 / c["variance"]).sum()),
            }
            for mn in (1, 30, 100)
            for c in [cells.filter(pl.col("n") >= mn)]
        ]
    ).with_columns(ratio=pl.col("chi_square") / pl.col("cells"))
    gof
    return bt, cells


@app.cell
def _(SIGMA_PILOT, best_pair, bt, cells, matches, paired, pl):
    # The biggest matchup effects, from a full-data fit, among well-sampled pairs.
    full = paired.fit(matches, SIGMA_PILOT, sigma_pair=best_pair)
    deck_strength = dict(zip(full.decks, full.deck_effects[list(full.decks.values())], strict=True))
    bt_strength = dict(zip(bt.decks, bt.deck_effects[list(bt.decks.values())], strict=True))
    top_pairs = (
        full.pair_frame()
        .with_columns(key=pl.concat_str(["deck_a", pl.lit(paired.PAIR_SEP), "deck_b"]))
        .join(cells.select("key", "n", "observed"), on="key")
        .filter(pl.col("n") >= 100)
        .with_columns(
            observed_pp=100 * (pl.col("observed") / pl.col("n") - 0.5),
            deck_only_pp=pl.struct("deck_a", "deck_b").map_elements(
                lambda r: float(
                    paired.edge_pp(bt_strength[r["deck_a"]] - bt_strength[r["deck_b"]])
                ),
                return_dtype=pl.Float64,
            ),
            with_pair_pp=pl.struct("deck_a", "deck_b", "pair_effect").map_elements(
                lambda r: float(
                    paired.edge_pp(
                        deck_strength[r["deck_a"]] - deck_strength[r["deck_b"]] + r["pair_effect"]
                    )
                ),
                return_dtype=pl.Float64,
            ),
        )
        .sort(pl.col("pair_effect").abs(), descending=True)
        .head(12)
        .select("deck_a", "deck_b", "n", "observed_pp", "deck_only_pp", "with_pair_pp")
    )
    return (top_pairs,)


@app.cell
def _(mo, top_pairs, viz):
    mo.vstack(
        [
            mo.md(
                "### The matchups deck strength gets most wrong\n\nPairs with ≥ 100 matches. "
                "Win-rate points for `deck_a` above 50%: observed, predicted from deck strength "
                "alone, and after the shrunk pair effect (and pilots)."
            ),
            top_pairs,
            mo.md(viz.ATTRIBUTION_MD),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
