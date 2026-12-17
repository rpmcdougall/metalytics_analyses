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
    # Deck or pilot? How much of a win rate is player skill?

    A deck's raw win rate mixes two things: how strong the deck is, and how strong the people
    who choose it are. If good players gravitate to a deck, its raw win rate overstates it, and
    a "sleeper" can just be a deck with a few strong regulars.

    **Model.** A paired-comparison (Bradley-Terry) logistic model with a random effect per pilot:

    $$\operatorname{logit} P(i \text{ beats } j) = (s_i - s_j) + (d_a - d_b),
    \qquad s_i \sim \mathcal{N}(0, \sigma_p^2)$$

    where $s$ is pilot skill and $d$ deck strength (log-odds). A Gaussian random effect fitted
    by MAP is ridge regression: pilots with few matches are shrunk toward average. Pilots who
    switch decks are what let the model tell deck from pilot apart.

    **How $\sigma_p$ is chosen.** Whole tournaments are held out at random: 70% train, 15%
    validation, 15% test.
    $\sigma_p$ is picked on validation log-loss, and test is scored once at the end. $\sigma_p = 0$
    is the deck-only model.
    """)
    return


@app.cell
def _(con, db):
    # One row per match: int_archetype_matches has both seats, so keep player_key < opponent_key.
    # Player keys are needed to fit pilot effects but are never displayed (q_private).
    matches = db.q_private(
        con,
        """
        select
            tournament_id,
            start_at,
            platform,
            player_key         as pilot,
            opponent_key       as opponent,
            archetype          as deck,
            opponent_archetype as opponent_deck,
            (case result when 'W' then 1.0 when 'D' then 0.5 else 0.0 end)::double as y
        from intermediate.int_archetype_matches
        where player_key < opponent_key
        order by start_at
        """,
    )
    return (matches,)


@app.cell
def _(matches, mo, pl):
    seats = pl.concat(
        [
            matches.select(pilot="pilot", deck="deck"),
            matches.select(pilot="opponent", deck="opponent_deck"),
        ]
    )
    per_pilot = seats.group_by("pilot").agg(n=pl.len(), decks=pl.col("deck").n_unique())
    switchers = per_pilot.filter(pl.col("decks") > 1)
    mo.md(f"""
    **Data.** {matches.height:,} matches between {per_pilot.height:,} pilots on
    {seats["deck"].n_unique()} archetypes ({matches["start_at"].min():%Y-%m-%d} to
    {matches["start_at"].max():%Y-%m-%d}). Median {int(per_pilot["n"].median())} matches per
    pilot. {switchers.height:,} pilots ({switchers.height / per_pilot.height:.0%}) played more
    than one deck; they hold {switchers["n"].sum() / per_pilot["n"].sum():.0%} of seats.
    """)
    return


@app.cell
def _(matches, paired):
    # Hold out whole tournaments at random (seeded). This isn't a forecast: the question is
    # whether skill estimated at some events carries over to other events. A split by date
    # doesn't work on this data anyway: two big paper weekends hold over 40% of matches.
    train, val, test = paired.split_by_group(matches, "tournament_id")
    return test, train, val


@app.cell
def _(paired, pl, train, val):
    SIGMAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    y_val = val["y"].to_numpy()
    grid = pl.DataFrame(
        {
            "sigma_pilot": SIGMAS,
            "val_log_loss": [
                paired.log_loss(paired.predict(paired.fit(train, s), val), y_val) for s in SIGMAS
            ],
        }
    )
    best_sigma = float(grid.sort("val_log_loss")["sigma_pilot"][0])
    return best_sigma, grid


@app.cell
def _(alt, best_sigma, grid, mo):
    grid_chart = (
        alt.Chart(grid)
        .mark_line(point=True)
        .encode(
            x=alt.X("sigma_pilot:Q", title="Pilot skill SD, σp (log-odds)"),
            y=alt.Y("val_log_loss:Q", title="Validation log-loss", scale=alt.Scale(zero=False)),
        )
        .properties(
            title=alt.Title(
                "How much pilot skill does the data support?",
                subtitle=f"Lowest validation log-loss at σp = {best_sigma}. σp = 0 is deck only.",
            )
        )
    )
    grid_chart
    return


@app.cell
def _(best_sigma, mo, np, paired, pl, test, train, val):
    # Score once on the held-out test weeks, refitting on train + validation.
    train_val = pl.concat([train, val])
    y_test = test["y"].to_numpy()
    deck_only = paired.fit(train_val, 0.0)
    with_pilots = paired.fit(train_val, best_sigma)

    def score(model, df):
        return paired.log_loss(paired.predict(model, df), df["y"].to_numpy()) if df.height else None

    # Test pilots never seen in training get skill 0, so also score the seen-pilot subset.
    seen = test.filter(
        pl.col("pilot").is_in(list(with_pilots.pilots))
        & pl.col("opponent").is_in(list(with_pilots.pilots))
    )
    scores = pl.DataFrame(
        {
            "model": ["coin flip", "deck only", f"deck + pilot (σp={best_sigma})"],
            "test_log_loss": [
                float(np.log(2)),
                paired.log_loss(paired.predict(deck_only, test), y_test),
                paired.log_loss(paired.predict(with_pilots, test), y_test),
            ],
            "seen_pilots_log_loss": [
                float(np.log(2)),
                score(deck_only, seen),
                score(with_pilots, seen),
            ],
        }
    )
    mo.vstack(
        [
            mo.md(
                f"### Out of sample\n\n{test.height:,} test matches; {seen.height:,} of them "
                "between two pilots seen in training. Lower is better; 0.693 is a coin flip."
            ),
            scores,
        ]
    )
    return


@app.cell
def _(best_sigma, matches, paired):
    # Descriptive fit on all matches at the chosen σp, plus the deck-only fit to compare.
    full = paired.fit(matches, best_sigma)
    full_deck_only = paired.fit(matches, 0.0)
    return full, full_deck_only


@app.cell
def _(full, full_deck_only, matches, np, paired, pl):
    MIN_SEATS = 1000
    seat_rows = pl.concat(
        [
            matches.select(pilot="pilot", deck="deck", opp="opponent_deck", y="y"),
            matches.select(pilot="opponent", deck="opponent_deck", opp="deck", y=1 - pl.col("y")),
        ]
    )
    skill = pl.DataFrame(
        {"pilot": list(full.pilots), "skill": full.pilot_effects[list(full.pilots.values())]},
        schema={"pilot": pl.String, "skill": pl.Float64},
    )
    by_deck = (
        seat_rows.join(skill, on="pilot", how="left")
        .group_by("deck")
        .agg(
            seats=pl.len(),
            raw_win_rate=pl.col("y").filter(pl.col("deck") != pl.col("opp")).mean(),
            pilot_skill=pl.col("skill").mean(),
        )
        .join(full.deck_frame(), on="deck")
        .join(full_deck_only.deck_frame().rename({"deck_effect": "deck_only_effect"}), on="deck")
    )
    seat_mean_skill = float(
        seat_rows.join(skill, on="pilot", how="left")["skill"].fill_null(0.0).mean() or 0.0
    )
    # Centre deck effects on the seat-weighted field, so 0 = an average deck in this field.
    w = by_deck["seats"].to_numpy()
    centre = float(np.average(by_deck["deck_effect"].to_numpy(), weights=w))
    centre_d = float(np.average(by_deck["deck_only_effect"].to_numpy(), weights=w))
    decks = (
        by_deck.with_columns(
            adjusted_pp=pl.col("deck_effect") - centre,
            deck_only_pp=pl.col("deck_only_effect") - centre_d,
        )
        .with_columns(
            adjusted_pp=pl.col("adjusted_pp").map_batches(paired.edge_pp),
            deck_only_pp=pl.col("deck_only_pp").map_batches(paired.edge_pp),
            # Relative to the average seat, not the average pilot: winners play more rounds
            # (and MTGO publishes only the top 32), so the average seat is above the average pilot.
            pilot_lift_pp=(pl.col("pilot_skill") - seat_mean_skill).map_batches(paired.edge_pp),
        )
        .with_columns(skill_share_pp=pl.col("deck_only_pp") - pl.col("adjusted_pp"))
        .sort("seats", descending=True)
    )
    big = decks.filter((pl.col("seats") >= MIN_SEATS) & (pl.col("deck") != "Unknown"))
    deck_sd = float(
        np.sqrt(np.average((by_deck["deck_effect"].to_numpy() - centre) ** 2, weights=w))
    )
    return MIN_SEATS, big, deck_sd, seat_mean_skill, skill


@app.cell
def _(best_sigma, deck_sd, mo, paired, skill):
    mo.md(f"""
    ## Deck vs pilot, in win-rate points

    - **Pilot:** σp = {best_sigma}. A pilot one SD above average gains
      **{paired.edge_pp(best_sigma):+.1f} pts** against an average pilot on an equal deck; +1 SD vs
      −1 SD is **{paired.edge_pp(2 * best_sigma):+.1f} pts**.
    - **Deck:** the seat-weighted SD of deck strength is {deck_sd:.2f} log-odds, i.e. one SD of
      deck choice is worth **{paired.edge_pp(deck_sd):+.1f} pts**.
    - Fitted skills of individual pilots are shrunk: their spread
      ({skill["skill"].std():.2f}) is smaller than σp by design, because most pilots have only a
      handful of matches.
    """)
    return


@app.cell
def _(MIN_SEATS, alt, big, mo, viz):
    long = big.unpivot(
        index=["deck", "seats"],
        on=["deck_only_pp", "adjusted_pp"],
        variable_name="model",
        value_name="edge_pp",
    )
    dots = (
        alt.Chart(long)
        .mark_point(filled=True, size=70)
        .encode(
            y=alt.Y("deck:N", sort="-x", title=None),
            x=alt.X("edge_pp:Q", title="Win-rate points vs an average deck"),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=["deck_only_pp", "adjusted_pp"], range=[viz.MUTED, viz.ACCENT]
                ),
                legend=alt.Legend(
                    title=None,
                    orient="top",
                    labelExpr="datum.value == 'adjusted_pp' ? 'pilot-adjusted' : 'deck only'",
                ),
            ),
            detail="deck:N",
        )
    )
    rule = (
        alt.Chart(big)
        .mark_rule(color=viz.MUTED)
        .encode(y=alt.Y("deck:N", sort="-x"), x="deck_only_pp:Q", x2="adjusted_pp:Q")
    )
    deck_chart = (rule + dots).properties(
        title=alt.Title(
            "Which decks' results come partly from their pilots?",
            subtitle=f"Archetypes with ≥ {MIN_SEATS:,} seats. Grey: deck-only model. Blue: after pilot skill.",
        ),
        height=alt.Step(18),
    )
    table = big.select(
        "deck", "seats", "raw_win_rate", "deck_only_pp", "adjusted_pp", "pilot_lift_pp"
    ).sort("pilot_lift_pp", descending=True)
    mo.vstack([deck_chart, table, mo.md(viz.ATTRIBUTION_MD)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Caveats

    - **Identity.** A pilot is a TopDeck id or a display name in the cache. The same person on
      Melee and MTGO counts as two pilots, and names shared by two people are already dropped
      upstream.
    - **Selection.** MTGO Challenges publish only the top 32 decks, and this table needs both
      decks public, so MTGO matches are mostly between winners. Paper (Melee) dominates the data.
    - **Skill is static.** One number per pilot over the whole window; people improve, and they
      learn some decks better than others.
    - **No intervals yet.** Next step: bootstrap by tournament to put an interval on σp and on
      each deck's adjustment.
    """)
    return


if __name__ == "__main__":
    app.run()
