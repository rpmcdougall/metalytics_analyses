# CLAUDE.md: metalytics_analyses

Notebook analyses on the [mtg_metalytics](https://github.com/rpmcdougall/mtg_metalytics)
warehouse. Setup, rules and the analysis index are in [README.md](README.md); link to it, don't
restate it. The pipeline's CLAUDE.md, decisions (`docs/decisions.md`) and mart grains apply to
any data read here.

## Commands
- `uv sync`; add deps with `uv add`, never pip.
- `uv run pytest -q` (offline) and `uv run ruff check . && uv run ruff format .` (line length 100).
- `uv run marimo export html analyses/<nn>/analysis.py -o /tmp/x.html` runs a notebook end to
  end. It exits 1 if a cell fails.

## Guard rails
- **Public repo, personal-use data.** Display only aggregates. Use `mla.db.q()` for anything
  shown, and `q_private()` only for in-memory modelling. Never print player names or ids,
  commit real-data HTML exports, or upload artifacts with real data.
- Notebooks read only through `mla.db.connect()`, which is read-only. Never write to the warehouse.
- Cloud sessions can't reach MotherDuck. Build a local DB from the decklist cache (README),
  and label findings with the date and the warehouse they ran on.
- Logic worth keeping becomes a dbt model in mtg_metalytics, not a helper here (D31 there).
- Distinguish confirmed findings from hypotheses in every analysis README.
- DuckDB is pinned to match mtg_metalytics (`duckdb==1.5.6`). Bump them together.
- Each session may push only to its assigned `claude/...` branch. Ask before merging.
