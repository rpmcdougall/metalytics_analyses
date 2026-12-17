import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from mla import db, viz

    viz.use_theme()
    con = db.connect()
    snapshot_db = os.environ.get("METALYTICS_SNAPSHOTS", "")
    mo.stop(
        not snapshot_db or not os.path.exists(snapshot_db),
        mo.md(
            "Set `METALYTICS_SNAPSHOTS` to a snapshot file built by `python -m mla.snapshots` "
            "(see this analysis's README)."
        ),
    )
    con.execute(f"attach '{snapshot_db}' as snap (read_only)")
    return alt, con, db, mo, np, pl, viz


@app.cell
def _(mo):
    mo.md(r"""
    # Does the sleeper score predict anything?

    The pipeline publishes, every day, an expected win rate for each archetype against the
    field (`ev_field`) and against the top decks (`ev_top6`), and flags sleepers. A backtest
    asks whether those numbers, **as they stood at the time**, said anything about what
    happened next.

    **Snapshots.** `mla.snapshots` rebuilt the warehouse weekly with `as_of` (mtg_metalytics
    D32): every window ends on the snapshot date, and later bans don't count. Outcomes come from
    the full warehouse.

    **Two questions:**
    1. *Win rates.* For every later match, take the latest score published **before** the match
       (a DuckDB `ASOF JOIN`) and score it as a prediction of the result. Baselines: a coin flip,
       and the archetype's raw win rate over the 180 days up to the snapshot.
    2. *Share.* Do low-share decks with a high `ev_top6` grow over the next 8 weeks?
    """)
    return


@app.cell
def _(con, db, mo):
    snap_summary = db.q(
        con,
        """
        select
            count(distinct as_of)                         as snapshots,
            min(as_of)                                    as first,
            max(as_of)                                    as last,
            count(*) filter (where is_sleeper)            as sleeper_flags,
            count(*) filter (where sleeper_label is not null) as labels
        from snap.backtest.sleeper_score
        """,
    )
    mo.vstack([mo.md("### Snapshots"), snap_summary])
    return


@app.cell
def _(con, db):
    HORIZON_DAYS = 56
    # Seat-level non-mirror results between known archetypes, each joined to the latest snapshot
    # strictly before the match day, then to the naive baseline for that snapshot.
    per_match = db.q(
        con,
        f"""
        with seats as (
            select
                start_at::date as match_day,
                archetype,
                (case result when 'W' then 1.0 when 'D' then 0.5 else 0.0 end)::double as y
            from intermediate.int_archetype_matches
            where archetype <> opponent_archetype
              and archetype <> 'Unknown'
              and opponent_archetype <> 'Unknown'
        ),

        snaps as (select distinct as_of from snap.backtest.sleeper_score),

        naive as (
            -- the archetype's raw win rate in the 180 days up to each snapshot
            select n.as_of, s.archetype, avg(s.y) as naive_rate
            from snaps as n
            join seats as s
              on s.match_day <= n.as_of
             and s.match_day > n.as_of - 180
            group by all
        ),

        joined as (
            select s.match_day, s.archetype, s.y, p.as_of, p.ev_field
            from seats as s
            asof join snap.backtest.sleeper_score as p
              on p.archetype = s.archetype
             and p.as_of < s.match_day
        )

        select j.*, coalesce(n.naive_rate, 0.5) as naive_rate
        from joined as j
        left join naive as n using (as_of, archetype)
        where j.match_day <= j.as_of + {HORIZON_DAYS}
          and j.ev_field is not null
        """,
    )
    return HORIZON_DAYS, per_match


@app.cell
def _(mo, np, per_match, pl):
    def brier(p, y):
        return float(np.mean((p - y) ** 2)) if len(y) else None

    def calibration_slope(p, y):
        """Least-squares slope of outcome on prediction, both centred at 50%: 1 = calibrated,
        > 1 = predictions too timid (over-shrunk), < 1 = too bold."""
        if len(y) < 3 or np.var(p) == 0:
            return None
        return float(np.polyfit(p - 0.5, y - 0.5, 1)[0])

    y = per_match["y"].to_numpy()
    scores = pl.DataFrame(
        {
            "predictor": ["coin flip", "naive: raw win rate, 180 days", "pipeline: ev_field"],
            "brier": [
                brier(np.full(len(y), 0.5), y),
                brier(per_match["naive_rate"].to_numpy(), y),
                brier(per_match["ev_field"].to_numpy(), y),
            ],
            "calibration_slope": [
                None,
                calibration_slope(per_match["naive_rate"].to_numpy(), y),
                calibration_slope(per_match["ev_field"].to_numpy(), y),
            ],
        }
    )
    mo.vstack(
        [
            mo.md(
                f"### 1. Win rates: {len(y):,} later seat-results\n\nBrier score: lower is "
                "better; 0.25 is a coin flip on decisive games. Per-match prediction from the "
                "deck alone is hard (analyses 02 and 03), so look at the ordering, not the size."
            ),
            scores,
        ]
    )
    return


@app.cell
def _(alt, per_match, pl, viz):
    MIN_SEATS = 30
    cells = (
        per_match.group_by("as_of", "archetype")
        .agg(n=pl.len(), realised=pl.col("y").mean(), predicted=pl.col("ev_field").first())
        .filter(pl.col("n") >= MIN_SEATS)
    )
    rho_by_snapshot = cells.group_by("as_of").agg(
        rho=pl.corr("predicted", "realised", method="spearman"), archetypes=pl.len()
    )
    line = (
        alt.Chart(pl.DataFrame({"x": [0.42, 0.58]}))
        .mark_line(color=viz.MUTED, strokeDash=[4, 4])
        .encode(x="x:Q", y="x:Q")
    )
    pts = (
        alt.Chart(cells)
        .mark_circle(opacity=0.45)
        .encode(
            x=alt.X(
                "predicted:Q",
                title="ev_field at the snapshot",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format="%"),
            ),
            y=alt.Y(
                "realised:Q",
                title="Win rate over the next 8 weeks",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format="%"),
            ),
            size=alt.Size("n:Q", legend=None),
            tooltip=["archetype", "as_of", "n", alt.Tooltip("realised", format=".1%")],
        )
    )
    (line + pts).properties(
        title=alt.Title(
            "Predicted vs realised, per archetype and snapshot",
            subtitle=f"Archetype-snapshots with ≥ {MIN_SEATS} later seats. Dashed: perfect calibration.",
        )
    )
    return cells, rho_by_snapshot


@app.cell
def _(cells, mo, pl, rho_by_snapshot):
    pooled = cells.select(pl.corr("predicted", "realised", method="spearman")).item()
    pooled_text = "n/a" if pooled is None else f"{pooled:.2f}"
    mo.vstack(
        [
            mo.md(
                f"Pooled rank correlation over {cells.height} archetype-snapshots: "
                f"**{pooled_text}**. Per snapshot below; early snapshots have few scorable "
                "archetypes because the cache is thin before October, and snapshots a week "
                "apart overlap, so they aren't independent."
            ),
            rho_by_snapshot.sort("as_of"),
        ]
    )
    return


@app.cell
def _(HORIZON_DAYS, con, db):
    # Share before and after each snapshot from the same weekly mart, so both sides use one
    # definition: decks in the 8 weeks before (as_of - 56, as_of] vs after (as_of, as_of + 56].
    shares = db.q(
        con,
        f"""
        with weeks as (select distinct start_week, total_decks from marts.meta_share),

        snaps as (
            select as_of, archetype, ev_top6, ev_top6_lb
            from snap.backtest.sleeper_score
            where ev_top6 is not null
        ),

        totals as (
            select
                s.as_of,
                sum(w.total_decks) filter (where w.start_week <= s.as_of)  as total_before,
                sum(w.total_decks) filter (where w.start_week > s.as_of)   as total_after
            from (select distinct as_of from snaps) as s
            join weeks as w
              on w.start_week > s.as_of - {HORIZON_DAYS}
             and w.start_week <= s.as_of + {HORIZON_DAYS}
            group by 1
        ),

        decks as (
            select
                s.as_of,
                s.archetype,
                sum(m.decks) filter (where m.start_week <= s.as_of)  as decks_before,
                sum(m.decks) filter (where m.start_week > s.as_of)   as decks_after
            from snaps as s
            join marts.meta_share as m
              on m.archetype = s.archetype
             and m.start_week > s.as_of - {HORIZON_DAYS}
             and m.start_week <= s.as_of + {HORIZON_DAYS}
            group by 1, 2
        )

        select
            s.as_of,
            s.archetype,
            s.ev_top6,
            coalesce(d.decks_before, 0)::double / t.total_before as share_before,
            coalesce(d.decks_after, 0)::double / t.total_after   as share_after
        from snaps as s
        join totals as t using (as_of)
        left join decks as d using (as_of, archetype)
        where t.total_before > 0 and t.total_after > 0
        """,
    )
    return (shares,)


@app.cell
def _(alt, mo, pl, shares, viz):
    SMALL = 0.05
    growth = shares.with_columns(
        # +0.2 pt keeps decks with zero share finite on the log scale
        log_growth=((pl.col("share_after") + 0.002) / (pl.col("share_before") + 0.002)).log()
    )
    small = growth.filter(pl.col("share_before") < SMALL)
    rho_small = small.select(pl.corr("ev_top6", "log_growth", method="spearman")).item()
    chart = (
        alt.Chart(small)
        .mark_circle(opacity=0.4, color=viz.ACCENT)
        .encode(
            x=alt.X(
                "ev_top6:Q",
                title="ev_top6 at the snapshot",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format="%"),
            ),
            y=alt.Y("log_growth:Q", title="log share growth, next 8 weeks vs previous 8"),
            tooltip=["archetype", "as_of"],
        )
        .properties(
            title=alt.Title(
                "Do well-positioned small decks grow?",
                subtitle=f"Archetype-snapshots under {SMALL:.0%} share.",
            )
        )
    )
    rho_text = "n/a" if rho_small is None else f"{rho_small:.2f}"
    mo.vstack(
        [
            mo.md(
                f"### 2. Share\n\nRank correlation of `ev_top6` with later share growth, "
                f"decks under {SMALL:.0%}: **{rho_text}** over {small.height} archetype-snapshots."
            ),
            chart,
            mo.md(viz.ATTRIBUTION_MD),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Caveats

    - **Hindsight in names.** Archetype rules are today's (no `rules_version`), so a deck named
      later is labelled with that name in earlier snapshots too.
    - **Overlap.** Weekly snapshots share most of their windows, so the effective sample is far
      smaller than the row counts.
    - **Per-match predictions are crude.** `ev_field` is an average against the field, not a
      prediction for a specific opponent or pilot.
    - Snapshot dates need eight weeks of data after them, so the latest snapshots can't be scored
      yet.
    """)
    return


if __name__ == "__main__":
    app.run()
