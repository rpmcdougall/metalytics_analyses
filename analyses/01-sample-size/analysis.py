import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from mla import db, viz

    viz.use_theme()
    con = db.connect()
    return alt, con, db, mo, np, pl, viz


@app.cell
def _(mo):
    mo.md(r"""
    # How many matches does it take to tell a 52% deck from a 50% deck?

    The matchup matrix reports a win rate for every pair of archetypes. Before reading anything
    into "Deck A beats Deck B 54% of the time", we need to know how much of that is signal.

    **Method.** A matchup is a binomial trial (draws count as half a win, which makes the
    binomial slightly conservative). For a true win rate $p_1$ against a null of 50%, a two-sided
    test at $\alpha = 0.05$ with power $1-\beta$ needs roughly

    $$n \approx \left(\frac{z_{1-\alpha/2}\,\sqrt{p_0(1-p_0)} + z_{1-\beta}\,\sqrt{p_1(1-p_1)}}{p_1 - p_0}\right)^2$$

    matches. Turned around, a pair with $n$ matches can only reliably detect an edge of at least
    $\text{MDE} \approx (z_{1-\alpha/2} + z_{1-\beta})\sqrt{0.25/n}$.
    """)
    return


@app.cell
def _():
    # Normal quantiles, written out to avoid a scipy dependency.
    Z_ALPHA = 1.959964  # two-sided alpha = 0.05
    Z_BETA = 0.841621  # power = 0.80
    P0 = 0.5
    return P0, Z_ALPHA, Z_BETA


@app.cell
def _(P0, Z_ALPHA, Z_BETA, pl):
    def matches_needed(p1: float) -> int:
        num = Z_ALPHA * (P0 * (1 - P0)) ** 0.5 + Z_BETA * (p1 * (1 - p1)) ** 0.5
        return int(-(-((num / (p1 - P0)) ** 2) // 1))  # ceiling

    needed = pl.DataFrame({"true_win_rate": [0.51, 0.52, 0.53, 0.55, 0.57, 0.60]}).with_columns(
        pl.col("true_win_rate")
        .map_elements(matches_needed, return_dtype=pl.Int64)
        .alias("matches_needed")
    )
    needed
    return matches_needed, needed


@app.cell
def _(matches_needed, mo, np):
    # Check the formula by simulation: at the computed n, a 52% deck should be detected
    # (95% interval excludes 50%) about 80% of the time.
    rng = np.random.default_rng(17)
    n_52 = matches_needed(0.52)
    wins = rng.binomial(n_52, 0.52, size=20_000)
    p_hat = wins / n_52
    half_width = 1.959964 * np.sqrt(p_hat * (1 - p_hat) / n_52)
    sim_power = float(np.mean(p_hat - half_width > 0.5))
    mo.md(f"Simulated power for a 52% deck at n = {n_52:,}: **{sim_power:.1%}** (target 80%).")
    return


@app.cell
def _(con, db):
    # One row per unordered pair: the matrix is symmetric, so keep archetype < opponent.
    pairs = db.q(
        con,
        """
        select
            archetype,
            opponent_archetype,
            matches,
            win_rate,
            win_rate_shrunk
        from marts.matchup_matrix
        where archetype < opponent_archetype
        """,
    )
    return (pairs,)


@app.cell
def _(P0, Z_ALPHA, Z_BETA, pairs, pl):
    z = 1.959964
    scored = (
        pairs.with_columns(
            # Wilson 95% interval, same formula as the pipeline's win_rate_lb.
            center=(pl.col("win_rate") + z**2 / (2 * pl.col("matches")))
            / (1 + z**2 / pl.col("matches")),
            spread=(
                z
                * (
                    pl.col("win_rate") * (1 - pl.col("win_rate")) / pl.col("matches")
                    + z**2 / (4 * pl.col("matches") ** 2)
                ).sqrt()
            )
            / (1 + z**2 / pl.col("matches")),
            mde=(Z_ALPHA + Z_BETA) * (P0 * (1 - P0) / pl.col("matches")).sqrt(),
        )
        .with_columns(
            lb=pl.col("center") - pl.col("spread"),
            ub=pl.col("center") + pl.col("spread"),
        )
        .with_columns(
            excludes_half=(pl.col("lb") > 0.5) | (pl.col("ub") < 0.5),
        )
    )
    return (scored,)


@app.cell
def _(mo, scored):
    total = scored.height
    clear = int(scored["excludes_half"].sum())
    median_n = int(scored["matches"].median())
    median_mde = float(scored["mde"].median())
    over_2pp = int((scored["matches"] >= 4_900).sum())
    mo.md(f"""
    ## What our matrix can actually say

    - **{total:,}** archetype pairs with at least one match in the window.
    - Median pair: **{median_n:,}** matches, so it can only reliably detect an edge of
      **±{median_mde:.0%}** or more.
    - **{clear:,}** pairs ({clear / max(total, 1):.0%}) have a 95% interval that excludes 50%.
      At $\\alpha = 0.05$, about 5% would do so by chance even if every matchup were a coin flip.
    - **{over_2pp:,}** pairs have enough matches (≈4,900) to detect a 2-point edge.
    """)
    return


@app.cell
def _(alt, mo, scored, viz):
    chart = (
        alt.Chart(scored)
        .mark_circle(opacity=0.5, size=28)
        .encode(
            x=alt.X("matches:Q", scale=alt.Scale(type="log"), title="Matches in the pair (log)"),
            y=alt.Y("win_rate:Q", title="Observed win rate", axis=alt.Axis(format="%")),
            color=alt.condition("datum.excludes_half", alt.value(viz.ACCENT), alt.value(viz.MUTED)),
            tooltip=[
                "archetype",
                "opponent_archetype",
                "matches",
                alt.Tooltip("win_rate", format=".1%"),
            ],
        )
        .properties(
            title=alt.Title(
                "Thin matchups produce the extreme win rates",
                subtitle="Blue: the 95% interval excludes 50%. The funnel is sampling noise.",
            )
        )
    )
    mo.vstack([chart, mo.md(viz.ATTRIBUTION_MD)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Takeaways and next steps

    - Most single matchup cells are too thin to read on their own. That is why the pipeline
      shrinks them toward 50% (`win_rate_shrunk`, D22) and why the sleeper score averages over
      the top 6 decks instead of trusting any single cell.
    - Next analysis (#3): does one strength number per deck (Bradley-Terry) explain the matrix
      about as well as the full pairwise table? If so, pairwise "sleeper" edges are mostly noise
      on top of overall deck strength.

    **Caveats.** Matches are not independent: the same pilot plays several rounds, so the true
    uncertainty is wider than the binomial says (see analysis #2 on pilots).
    """)
    return


if __name__ == "__main__":
    app.run()
