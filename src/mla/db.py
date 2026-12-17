"""Warehouse access for analyses: one connection rule and one privacy guard.

Connection rule (first match wins):
1. ``MOTHERDUCK_TOKEN`` set -> ``md:<MOTHERDUCK_DATABASE>`` (default ``metalytics``), the
   production warehouse. Only reachable from your own machine or GitHub Actions.
2. ``METALYTICS_DB_PATH`` set -> that local DuckDB file, built by mtg_metalytics (see README).
   This is the path for cloud sessions, which can't reach MotherDuck.
3. Otherwise ``../mtg_metalytics/data/metalytics.duckdb`` (the pipeline's default local DB).

Local files open read-only. For MotherDuck, use a read-scaling token (read-only by design)
rather than relying on this code: analyses never write to the warehouse.

Privacy guard (mtg_metalytics D13/D15): this repo is public and the decklist cache is for
personal use, so player-level columns must never reach a rendered output. ``q()`` refuses any
result with a player column. ``q_private()`` returns them for in-memory modelling (e.g. a
random effect per pilot); aggregate before you display anything.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import polars as pl

# Column names that identify a player. Matched case-insensitively against result columns.
PLAYER_COLUMNS = frozenset(
    {
        "player",
        "player_key",
        "player_name",
        "player_id",
        "opponent_key",
        "opponent_player_key",
        "opponent_name",
        "opponent_id",
        "pilot",
        "name",
    }
)

DEFAULT_LOCAL = Path(__file__).resolve().parents[2].parent / "mtg_metalytics/data/metalytics.duckdb"


class PlayerDataError(ValueError):
    """A query meant for display returned player-level columns."""


def target() -> str:
    """Return the database the connection rule picks, without connecting."""
    if os.environ.get("MOTHERDUCK_TOKEN"):
        return f"md:{os.environ.get('MOTHERDUCK_DATABASE', 'metalytics')}"
    return os.environ.get("METALYTICS_DB_PATH") or str(DEFAULT_LOCAL)


def connect(database: str | None = None) -> duckdb.DuckDBPyConnection:
    """Open a connection to ``database`` (default: ``target()``); local files are read-only."""
    db = database or target()
    if db.startswith("md:"):
        # Not enforced here: use a MotherDuck read-scaling token for read-only access.
        return duckdb.connect(db)
    if not Path(db).exists():
        raise FileNotFoundError(
            f"No warehouse at {db}. Set MOTHERDUCK_TOKEN, or build a local DB with "
            "mtg_metalytics and point METALYTICS_DB_PATH at it (see README)."
        )
    return duckdb.connect(db, read_only=True)


def player_columns(columns: list[str]) -> list[str]:
    """The columns in ``columns`` that identify a player."""
    return [c for c in columns if c.lower() in PLAYER_COLUMNS]


def q(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pl.DataFrame:
    """Run ``sql`` and return a polars frame that is safe to display.

    Raises ``PlayerDataError`` if the result has a player column.
    """
    df = con.execute(sql, params or []).pl()
    found = player_columns(df.columns)
    if found:
        raise PlayerDataError(
            f"Result has player columns {found}. Aggregate them away, or use q_private() "
            "for in-memory modelling and never display its result."
        )
    return df


def q_private(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> pl.DataFrame:
    """Run ``sql`` with player columns allowed. Never render the result."""
    return con.execute(sql, params or []).pl()
