"""The connection rule and the player-column guard. Offline: in-memory and temp DuckDB only."""

import duckdb
import pytest

from mla import db


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute("create table t as select 'Burn' as archetype, 'alice' as player_key, 3 as wins")
    return c


def test_target_prefers_motherduck(monkeypatch):
    monkeypatch.setenv("MOTHERDUCK_TOKEN", "dummy")
    monkeypatch.setenv("METALYTICS_DB_PATH", "/x.duckdb")
    monkeypatch.delenv("MOTHERDUCK_DATABASE", raising=False)
    assert db.target() == "md:metalytics"
    monkeypatch.setenv("MOTHERDUCK_DATABASE", "other")
    assert db.target() == "md:other"


def test_target_falls_back_to_local(monkeypatch):
    monkeypatch.delenv("MOTHERDUCK_TOKEN", raising=False)
    monkeypatch.setenv("METALYTICS_DB_PATH", "/x.duckdb")
    assert db.target() == "/x.duckdb"
    monkeypatch.delenv("METALYTICS_DB_PATH")
    assert db.target().endswith("mtg_metalytics/data/metalytics.duckdb")


def test_connect_missing_file_explains(tmp_path):
    with pytest.raises(FileNotFoundError, match="METALYTICS_DB_PATH"):
        db.connect(str(tmp_path / "nope.duckdb"))


def test_connect_local_is_read_only(tmp_path):
    path = str(tmp_path / "w.duckdb")
    duckdb.connect(path).close()
    c = db.connect(path)
    with pytest.raises(duckdb.Error):
        c.execute("create table x (i int)")


def test_q_refuses_player_columns(con):
    with pytest.raises(db.PlayerDataError, match="player_key"):
        db.q(con, "select * from t")


def test_q_is_case_insensitive(con):
    with pytest.raises(db.PlayerDataError):
        db.q(con, "select player_key as Pilot from t")


def test_q_allows_aggregates(con):
    out = db.q(con, "select archetype, count(distinct player_key) as players from t group by 1")
    assert out.to_dicts() == [{"archetype": "Burn", "players": 1}]


def test_q_private_allows_player_columns(con):
    assert db.q_private(con, "select * from t").columns == ["archetype", "player_key", "wins"]
