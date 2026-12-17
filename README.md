# metalytics_analyses

Notebook analyses of the Modern metagame on top of the
[mtg_metalytics](https://github.com/rpmcdougall/mtg_metalytics) warehouse. That repo owns ingestion,
the dbt models and the mart contract. This one asks questions of the data and writes up the answers.

> Data provided by [TopDeck.gg](https://topdeck.gg). Paper events from [Melee.gg](https://melee.gg)
> and online events from [MTGO](https://www.mtgo.com/decklists), via the community
> [MTGODecklistCache](https://github.com/Jiliac/MTGODecklistCache). Personal, non-commercial use:
> only aggregates are published.

## Analyses

| # | Question | Status | Finding |
|---|---|---|---|
| [01](analyses/01-sample-size/) | How many matches does it take to tell a 52% deck from a 50% deck? | draft | ~4,900. The median matchup has 14 matches, so single cells are mostly noise |
| [02](analyses/02-pilot-skill/) | Deck or pilot: how much of a win rate is player skill? | draft | 1 SD of pilot skill ≈ +7.4 pts vs ≈ +3.5 for deck; adjusting for pilots moves decks < 0.7 pts |
| [03](analyses/03-matrix-structure/) | Is the matchup matrix mostly one strength number per deck (Bradley-Terry)? | draft | No: pair effects (σg ≈ 0.3) matter as much as pilot skill; the pipeline's shrink-to-50% matches the structured model |
| [04](analyses/04-nash-meta/) | What's the game-theory-optimal deck against today's field? | draft | No clear best response; the robust equilibrium mixes ~6 decks; Creativity and Living End are thin-data candidates |
| [05](analyses/05-sleeper-backtest/) | Does the sleeper score predict anything? (backtest) | draft | Weakly: archetype ordering Spearman 0.20; `ev_field` is over-shrunk (calibration slope 1.38); `ev_top6` doesn't forecast share growth; no sleeper flag fired in 14 snapshots |
| [06](analyses/06-deck-clusters/) | Do decklist clusters agree with the archetype rules? | draft | Yes (ARI 0.84, NMI 0.91); Unknown decks form 3 candidate archetypes: blue control, black sacrifice, Gruul Wrenn and Six. Added as rules (Dimir Control, Golgari Graveyard, Gruul Valakut) |
| 07 | Where did Bloodchief players go after the 2026-11-30 ban? | wait for late January data | |

## Setup

```bash
uv sync
uv run marimo edit analyses/01-sample-size/analysis.py                      # interactive
uv run marimo export html analyses/01-sample-size/analysis.py -o /tmp/01.html  # run + render
```

`mla.db.connect()` picks the warehouse:

1. `MOTHERDUCK_TOKEN` set: MotherDuck (`MOTHERDUCK_DATABASE`, default `metalytics`). Use a
   read-scaling token; analyses never write.
2. `METALYTICS_DB_PATH` set: that local DuckDB file (opened read-only).
3. Otherwise `../mtg_metalytics/data/metalytics.duckdb`.

**Cloud sessions can't reach MotherDuck** (or TopDeck), but they can build a local warehouse from
the public decklist cache. It covers Melee and MTGO only, which is enough to develop an analysis.
Run the final version against MotherDuck.

```bash
cd ../mtg_metalytics
export METALYTICS_DB_PATH=/tmp/cache.duckdb
uv run metalytics ingest --source decklistcache --days 200 && uv run metalytics build
```

## Rules

- **Only aggregates leave the notebook.** The repo is public and the cache data is personal-use
  (mtg_metalytics D13, D15). `mla.db.q()` refuses results with player columns. `q_private()`
  allows them for in-memory modelling, so aggregate before displaying. marimo stores no
  outputs in the `.py` file, and `*.html` is git-ignored: render exports outside the repo.
- **Read marts first.** Reading `intermediate.*` is fine, but those tables aren't a contract:
  list every table an analysis reads in its README.
- **Don't rebuild the pipeline here.** If a metric is worth keeping, promote it to a dbt model
  in mtg_metalytics (D31 there).
- Attribution (`mla.viz.ATTRIBUTION_MD`) goes under every chart that gets published.

## Adding an analysis

1. `analyses/NN-short-name/analysis.py` (marimo) plus `README.md`: question, method, tables
   read, finding (with the date and which warehouse it ran on), caveats, what you learned.
2. Add a row to the table above.
3. CI runs every notebook against the pipeline's made-up fixture data, so it has to run on tiny
   data too.
