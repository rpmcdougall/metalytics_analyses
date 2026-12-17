# 05 · Does the sleeper score predict anything?

**Question.** Scored as it stood at past date T, does the pipeline's expected win rate
(`ev_field`, `ev_top6`) say anything about what happened over the next 8 weeks?

**Method.**
- **Snapshots.** `python -m mla.snapshots` copies a *local* warehouse and rebuilds it once per
  date with `--var as_of=T` (mtg_metalytics D32), keeping `marts.sleeper_score` with an `as_of`
  column. Snapshot files are git-ignored like every `*.duckdb`.
- **Win rates.** Each later non-mirror seat-result is joined to the latest snapshot strictly
  before its match day with a DuckDB `ASOF JOIN`, then scored by Brier score and calibration
  slope against a coin flip and a naive baseline (the archetype's raw 180-day win rate up to T).
  Archetype-level: Spearman between `ev_field` and the realised win rate (≥ 30 seats).
- **Share.** For decks under 5% share, Spearman between `ev_top6` and log share growth (next
  8 weeks of `marts.meta_share` vs the previous 8).

**Reads.** `intermediate.int_archetype_matches`, `marts.meta_share`, and the snapshot file's
`backtest.sleeper_score`.

**Run it.**
```bash
uv run python -m mla.snapshots --source ../mtg_metalytics/data/metalytics.duckdb \
  --out data/snapshots.duckdb --start 2026-07-19 --end 2026-10-18
METALYTICS_SNAPSHOTS=data/snapshots.duckdb uv run marimo edit analyses/05-sleeper-backtest/analysis.py
```
Each snapshot is a full rebuild (about 13 s each on the cache-only DB). Snapshots are local
only: `mla.snapshots` drops `MOTHERDUCK_TOKEN`, so to backtest MotherDuck data, copy it to a
local file first.

**Finding (local cache-only DB, 14 weekly snapshots 2026-07-19..2026-10-18, run 2026-12-17).**
- **No sleeper flag or label fired in any snapshot**, so the label itself can't be backtested
  yet. The test falls back to the scores behind it.
- **Per match, the score barely beats a coin flip**, like every deck-only model in analyses
  02–03. Brier over 70,014 seat-results: coin flip 0.24339, naive 180-day rate 0.24314,
  `ev_field` 0.24310.
- **Calibration differs in direction.** The naive rate is over-confident (slope 0.63), and
  `ev_field` is under-confident (slope 1.38): its shrinkage toward 50% is about a third too
  strong for this horizon. That fits analysis 03, where the shrink-to-50% matrix matched a
  structured model on log-loss but not on spread.
- **Archetype ordering is weakly right.** Spearman 0.20 over 227 archetype-snapshots. The
  per-snapshot values swing from -0.6 to +0.5, because the cache is thin before October and
  most early snapshots have under ten scorable archetypes.
- **High `ev_top6` doesn't forecast growth.** For decks under 5% share, Spearman with later
  share growth is 0.03 (478 archetype-snapshots). "Well positioned" is not what makes a
  deck catch on, at least over 8 weeks.

**Caveats.**
- Archetype rules are today's, so later names are back-applied to earlier snapshots.
- Weekly snapshots overlap, so the effective sample is much smaller than the row counts.
- Cache-only data (no TopDeck), and few events before October.

**Learned.** Point-in-time correctness (rebuild the windows, don't filter the outputs),
`ASOF JOIN` for "latest known value before the event", proper scoring rules and calibration
slope, and why a forecast must beat a naive baseline, not just a coin flip.
