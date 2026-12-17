"""Snapshot orchestration with a fake build: offline, no pipeline needed."""

from datetime import date

import duckdb
import pytest

from mla import snapshots


def test_dates_between_includes_both_ends():
    got = snapshots.dates_between(date(2026, 8, 1), date(2026, 8, 15), 7)
    assert got == [date(2026, 8, 1), date(2026, 8, 8), date(2026, 8, 15)]
    with pytest.raises(ValueError):
        snapshots.dates_between(date(2026, 8, 1), date(2026, 8, 2), 0)


def fake_build(db_path, as_of):
    """Stands in for `metalytics build --var as_of=...`: writes a mart that depends on as_of."""
    c = duckdb.connect(str(db_path))
    c.execute("create schema if not exists marts")
    c.execute(
        "create or replace table marts.sleeper_score as "
        f"select 'Burn' as archetype, {as_of.day}::double as ev_top6"
    )
    c.close()


def test_build_snapshots_stacks_marts_and_leaves_source_alone(tmp_path):
    source = tmp_path / "source.duckdb"
    c = duckdb.connect(str(source))
    c.execute("create table marker as select 1 as x")
    c.close()
    out = tmp_path / "snap.duckdb"
    dates = [date(2026, 8, 1), date(2026, 8, 8)]

    n = snapshots.build_snapshots(source, out, dates, fake_build)
    assert n == 2
    got = (
        duckdb.connect(str(out))
        .execute("select as_of, archetype, ev_top6 from backtest.sleeper_score order by as_of")
        .fetchall()
    )
    assert got == [(date(2026, 8, 1), "Burn", 1.0), (date(2026, 8, 8), "Burn", 8.0)]
    src = duckdb.connect(str(source))
    assert src.execute(
        "select count(*) from information_schema.tables where table_name = 'sleeper_score'"
    ).fetchone() == (0,)


def test_build_snapshots_refuses_to_overwrite_source(tmp_path):
    source = tmp_path / "source.duckdb"
    duckdb.connect(str(source)).close()
    with pytest.raises(ValueError):
        snapshots.build_snapshots(source, source, [date(2026, 8, 1)], fake_build)


def test_pipeline_build_passes_vars_and_stays_local(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, cwd, env, check, stdout):
        seen.update(cmd=cmd, env=env)

    monkeypatch.setattr(snapshots.subprocess, "run", fake_run)
    monkeypatch.setenv("MOTHERDUCK_TOKEN", "not-a-real-token")
    build = snapshots.pipeline_build(tmp_path, ["min_matches=1"])
    build(tmp_path / "w.duckdb", date(2026, 10, 4))
    assert seen["cmd"][-4:] == ["--var", "as_of=2026-10-04", "--var", "min_matches=1"]
    assert "MOTHERDUCK_TOKEN" not in seen["env"]
    assert seen["env"]["METALYTICS_DB_PATH"] == str(tmp_path / "w.duckdb")
