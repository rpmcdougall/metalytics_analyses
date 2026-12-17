"""Point-in-time snapshots of the sleeper score, for backtesting (mtg_metalytics D32).

For each date T: copy a *local* warehouse file, rebuild it with ``--var as_of=T`` (so every
window ends at T and later bans don't count), and keep ``marts.sleeper_score`` with an
``as_of`` column. The source file is never modified, and MotherDuck is never touched: the
rebuild runs with ``MOTHERDUCK_TOKEN`` removed from its environment.

Usage (from this repo, with mtg_metalytics checked out next to it):

    uv run python -m mla.snapshots --source /tmp/cache.duckdb --out /tmp/snapshots.duckdb \\
        --start 2026-08-01 --end 2026-10-15 --every-days 7
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import duckdb

DEFAULT_PIPELINE = Path(__file__).resolve().parents[2].parent / "mtg_metalytics"


def dates_between(start: date, end: date, every_days: int) -> list[date]:
    """start, start + every_days, ... up to and including end."""
    if every_days < 1:
        raise ValueError("every_days must be >= 1")
    out, d = [], start
    while d <= end:
        out.append(d)
        d += timedelta(days=every_days)
    return out


def pipeline_build(
    pipeline: Path, extra_vars: list[str] | None = None
) -> Callable[[Path, date], None]:
    """A build function that runs ``metalytics build --var as_of=T`` in the pipeline checkout
    against ``db_path``, local only. ``extra_vars`` are more ``k=v`` vars (the fixture needs
    ``min_matches=1``)."""
    more = [arg for kv in extra_vars or [] for arg in ("--var", kv)]

    def build(db_path: Path, as_of: date) -> None:
        drop = {"MOTHERDUCK_TOKEN", "VIRTUAL_ENV"}  # local only; use the pipeline's own venv
        env = {k: v for k, v in os.environ.items() if k not in drop}
        env.update(METALYTICS_DB_PATH=str(db_path), DO_NOT_TRACK="1")
        subprocess.run(
            ["uv", "run", "metalytics", "build", "--var", f"as_of={as_of.isoformat()}", *more],
            cwd=pipeline,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    return build


def build_snapshots(
    source: Path, out: Path, dates: list[date], build: Callable[[Path, date], None]
) -> int:
    """Write ``backtest.sleeper_score`` (all mart columns + ``as_of``) to ``out``. Returns rows."""
    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve():
        raise ValueError("out must differ from source")
    if not source.exists():
        raise FileNotFoundError(source)
    sink = duckdb.connect(str(out))
    sink.execute("create schema if not exists backtest")
    sink.execute("drop table if exists backtest.sleeper_score")
    with tempfile.TemporaryDirectory() as tmp:
        for i, d in enumerate(dates):
            work = Path(tmp) / "work.duckdb"
            shutil.copyfile(source, work)
            build(work, d)
            sink.execute(f"attach '{work}' as w (read_only)")
            select = f"select date '{d.isoformat()}' as as_of, * from w.marts.sleeper_score"
            if i == 0:
                sink.execute(f"create table backtest.sleeper_score as {select}")
            else:
                sink.execute(f"insert into backtest.sleeper_score by name {select}")
            sink.execute("detach w")
            work.unlink()
    n = sink.execute("select count(*) from backtest.sleeper_score").fetchone()[0]
    sink.close()
    return int(n)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", type=Path, required=True, help="local warehouse with raw data")
    p.add_argument("--out", type=Path, required=True, help="snapshot file to (re)write")
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat, required=True)
    p.add_argument("--every-days", type=int, default=7)
    p.add_argument("--pipeline", type=Path, default=DEFAULT_PIPELINE)
    p.add_argument("--var", action="append", default=[], help="extra build var, k=v")
    a = p.parse_args()
    dates = dates_between(a.start, a.end, a.every_days)
    n = build_snapshots(a.source, a.out, dates, pipeline_build(a.pipeline, a.var))
    print(f"{len(dates)} snapshots, {n} rows -> {a.out}")


if __name__ == "__main__":
    main()
