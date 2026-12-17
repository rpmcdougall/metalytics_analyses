import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from mla import db, games, viz

    viz.use_theme()
    con = db.connect()
    return alt, con, db, games, mo, np, pl, viz


@app.cell
def _(mo):
    mo.md(r"""
    # What's the game-theory-optimal deck choice against today's field?

    Treat Modern as a two-player game where each player picks a deck. With the matchup matrix
    $P$ ($P_{ab}$ = chance deck $a$ beats deck $b$), three questions follow:

    1. **Best response:** against the field people actually bring, which deck has the best
       expected win rate? (The pipeline's EV, recomputed here as a cross-check.)
    2. **Nash equilibrium:** which mix of decks can no single deck beat on average? It's the
       meta's "unexploitable" end state, found by linear programming.
    3. **Dynamics:** if players drift toward whatever beats the current field (replicator
       dynamics), which decks grow from today's shares?

    $P$ is uncertain, so every answer is recomputed on posterior draws of the matrix: each pair's
    win rate is drawn from a Beta distribution centred on the pipeline's shrunk estimate (D22).
    That shows which conclusions survive the noise found in analysis 01.

    **Field:** paper shares over the last 60 days (`marts.meta_share_by_platform`), without
    Unknown and without decks killed by the ban (`int_archetype_status.is_dead`), renormalised.
    """)
    return


@app.cell
def _(con, db, pl):
    MIN_SHARE = 0.01
    field_rows = db.q(
        con,
        """
        select f.archetype, f.share
        from marts.meta_share_by_platform as f
        left join intermediate.int_archetype_status as s using (archetype)
        where f.platform = 'paper'
          and f.archetype <> 'Unknown'
          and not coalesce(s.is_dead, false)
        """,
    )
    kept = field_rows.filter(pl.col("share") >= MIN_SHARE)
    if kept.height < 2:  # tiny fixture data: keep everything
        kept = field_rows
    kept = kept.with_columns(share=pl.col("share") / pl.col("share").sum()).sort(
        "share", descending=True
    )
    decks = kept["archetype"].to_list()
    pairs = db.q(
        con,
        """
        select archetype, opponent_archetype, win_rate_shrunk,
               wins + 0.5 * draws   as w,
               losses + 0.5 * draws as l,
               prior_k
        from marts.matchup_matrix
        """,
    )
    return MIN_SHARE, decks, kept, pairs


@app.cell
def _(decks, games, kept, pairs):
    p_hat = games.matrix(pairs, decks, "win_rate_shrunk")
    # Directed counts: w = wins of the row deck (draws as halves), l = its losses.
    wins = games.matrix(pairs, decks, "w", fill=0.0)
    losses = games.matrix(pairs, decks, "l", fill=0.0)
    prior_k = float(pairs["prior_k"].max() or 0.0) if pairs.height else 0.0
    field = kept["share"].to_numpy()
    return field, losses, p_hat, prior_k, wins


@app.cell
def _(decks, field, games, losses, np, p_hat, prior_k, wins):
    N_DRAWS = 500
    rng = np.random.default_rng(11)
    nash_hat, _ = games.nash(p_hat)
    ev_hat = games.expected_win_rate(p_hat, field)
    nash_draws, best_draws = [], []
    for _ in range(N_DRAWS):
        p = games.sample_matrix(wins, losses, max(prior_k, 1.0), rng)
        nash_draws.append(games.nash(p)[0])
        best_draws.append(np.argmax(games.expected_win_rate(p, field)))
    nash_draws = np.array(nash_draws)
    best_draws = np.bincount(best_draws, minlength=len(decks)) / N_DRAWS
    return N_DRAWS, best_draws, ev_hat, nash_draws, nash_hat


@app.cell
def _(best_draws, decks, ev_hat, field, nash_draws, nash_hat, pl):
    summary = pl.DataFrame(
        {
            "deck": decks,
            "field_share": field,
            "ev_vs_field": ev_hat,
            "p_best_response": best_draws,
            "nash_weight": nash_hat,
            "p_in_nash": (nash_draws > 0.01).mean(axis=0),
            "nash_weight_mean": nash_draws.mean(axis=0),
        }
    ).sort("ev_vs_field", descending=True)
    return (summary,)


@app.cell
def _(MIN_SHARE, N_DRAWS, mo, summary, viz):
    mo.vstack(
        [
            mo.md(f"""
    ## Best response and equilibrium

    {summary.height} decks with ≥ {MIN_SHARE:.0%} of the paper field. `ev_vs_field`: expected win
    rate against today's field. `p_best_response`: share of {N_DRAWS} posterior draws where the
    deck is the single best choice. `nash_weight`: the equilibrium mix at the point estimate.
    `p_in_nash`: share of draws where the deck gets > 1% of the equilibrium.
    """),
            summary,
            mo.md(viz.ATTRIBUTION_MD),
        ]
    )
    return


@app.cell
def _(alt, summary, viz):
    long = summary.unpivot(
        index="deck", on=["field_share", "nash_weight_mean"], variable_name="mix", value_name="w"
    )
    alt.Chart(long).mark_bar().encode(
        y=alt.Y("deck:N", sort=summary["deck"].to_list(), title=None),
        x=alt.X("w:Q", title="Share", axis=alt.Axis(format="%")),
        yOffset="mix:N",
        color=alt.Color(
            "mix:N",
            scale=alt.Scale(
                domain=["field_share", "nash_weight_mean"], range=[viz.MUTED, viz.ACCENT]
            ),
            legend=alt.Legend(
                title=None,
                orient="top",
                labelExpr="datum.value == 'field_share' ? 'today (paper)' : 'equilibrium (mean over draws)'",
            ),
        ),
    ).properties(
        title=alt.Title(
            "Today's field vs the unexploitable mix",
            subtitle="Decks sorted by expected win rate against today's field.",
        ),
        height=alt.Step(11),
    )
    return


@app.cell
def _(decks, field, games, p_hat, pl):
    STEPS = 60
    path = games.replicator(p_hat, field, steps=STEPS, eta=2.0)
    dynamics = pl.DataFrame(
        [
            {"step": t, "deck": d, "share": float(path[t, i])}
            for t in range(STEPS + 1)
            for i, d in enumerate(decks)
        ]
    )
    movers = (
        pl.DataFrame({"deck": decks, "start": path[0], "end": path[-1]})
        .with_columns(change=pl.col("end") - pl.col("start"))
        .sort("change", descending=True)
    )
    return dynamics, movers


@app.cell
def _(alt, dynamics, movers, viz):
    top = movers.head(5)["deck"].to_list()
    alt.Chart(dynamics.filter(dynamics["deck"].is_in(top))).mark_line().encode(
        x=alt.X("step:Q", title="Rounds of players copying what wins"),
        y=alt.Y("share:Q", title="Share of field", axis=alt.Axis(format="%")),
        color=alt.Color("deck:N", title=None, legend=alt.Legend(orient="top")),
    ).properties(
        title=alt.Title(
            "If players drift toward what beats the field",
            subtitle="Replicator dynamics from today's paper shares; the five biggest gainers. "
            "A toy model, not a forecast.",
        )
    ) | alt.Chart(movers).mark_bar(color=viz.ACCENT).encode(
        y=alt.Y("deck:N", sort="-x", title=None),
        x=alt.X("change:Q", title="Change in share", axis=alt.Axis(format="+%")),
    ).properties(height=alt.Step(11), width=220)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Caveats

    - **The matrix is the pipeline's** (180-day window, pooled sources, pilots not adjusted).
      Analysis 03 found that pilot skill adds information the matrix lacks.
    - **Equilibria aren't unique** in general. The LP returns one; the posterior draws show how
      stable its support is.
    - **Replicator dynamics are a toy.** Real players respond to coverage, card prices, bans and
      what they already own, not just expected win rate.
    - **Pairs with no matches** count as 50% and stay that way in every draw.
    """)
    return


if __name__ == "__main__":
    app.run()
