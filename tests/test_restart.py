"""Restarts: a restored snapshot carries on exactly where the stream stopped."""

import pytest
from fastapi.testclient import TestClient

from amlwatch import api
from amlwatch.monitor import Monitor
from amlwatch.restart import compare
from amlwatch.snapshot import load, save
from amlwatch.triage import RETAIN, History


@pytest.fixture(scope="module")
def runs():
    return {r.name: r for r in compare(seed=7, days=150, restart_day=75)}


def test_snapshot_restart_matches_the_uninterrupted_stream(runs):
    r = runs["snapshot"]
    assert r.alerts > 0
    assert (r.missed, r.extra, r.decisions_differ, r.reraised, r.id_clashes) == (0, 0, 0, 0, 0)


def test_cold_restart_reuses_alert_ids_and_replay_reraises_old_alerts(runs):
    assert runs["cold"].id_clashes > 0
    assert runs["replay"].reraised > 0 and runs["replay"].id_clashes > 0


def test_known_senders_and_cooldowns_survive_a_save(tmp_path, mk):
    txns = [mk(h, "in", 200, "ach", counterparty=f"S{(h // 4) % 12}") for h in range(0, 24 * 10, 4)]
    monitor, history = Monitor(), History(retain=RETAIN)
    for t in txns:
        history.add(t)
        monitor.ingest(t)
    assert monitor.alerts and monitor._known_senders["ACC1"]  # a fan-in fired; senders aged into "known"
    save(tmp_path / "state.json.gz", monitor, history)
    m, h, extra = load(tmp_path / "state.json.gz")
    assert m._known_senders == monitor._known_senders and m._last_alert == monitor._last_alert
    assert [a.alert_id for a in m.alerts] == [a.alert_id for a in monitor.alerts]
    assert h.by_id == history.by_id and h._paid_evicted == history._paid_evicted and extra == {}
    later = mk(24 * 10 + 1, "in", 200, "ach", counterparty="S99")
    assert m.ingest(later) == monitor.ingest(later)


def test_api_saves_decisions_and_dispositions(monkeypatch, tmp_path):
    monkeypatch.setenv("AMLWATCH_SEED_DEMO", "0")
    monkeypatch.setattr(api, "STATE_PATH", str(tmp_path / "state.json.gz"))
    api.STATE = api._State()
    txns = [
        {"txn_id": f"T{i}", "ts": f"2026-03-02T{h:02d}:00:00", "account_id": "ACC9", "counterparty_id": "CASH",
         "direction": "in", "amount": amt, "channel": "cash"}
        for i, h, amt in ((1, 9, 9400), (2, 11, 8800), (3, 13, 9100))
    ]
    with TestClient(api.app) as c:
        alert_id = c.post("/transactions", json=txns).json()[0]["alert_id"]
        c.post(f"/alerts/{alert_id}/disposition", json={"outcome": "escalated", "reviewer": "inv1"})
        before = c.get(f"/alerts/{alert_id}").json()
    api.STATE = api._State()  # a new process: the shutdown above saved, startup restores
    with TestClient(api.app) as c:
        assert c.get(f"/alerts/{alert_id}").json() == before
        assert [d["reviewer"] for d in c.get("/dispositions").json()] == ["inv1"]
        nxt = {**txns[0], "txn_id": "T4", "ts": "2026-03-02T15:00:00"}
        assert c.post("/transactions", json=[nxt]).json() == []  # cooldown survived: no second alert
