"""Save and restore the live state, so a restart picks up where the stream left off.

The live state is more than the last 37 days of transactions. The monitor also remembers
which senders each account has had before (fan-in only counts new ones), when it last raised
each typology on each account (the cooldown), and how many alerts it has raised (alert ids
are numbered from that). History keeps the per-(account, counterparty) payment counts that
source of funds reads after the payments themselves have aged out. None of that can be
rebuilt from a replay of the retention window. `restart.py` measures what each way of
coming back gets wrong.

A snapshot is gzipped JSON: every transaction the state still refers to, once, plus the
indexes that refer to them by id.
"""

from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict, deque
from dataclasses import asdict, fields
from datetime import datetime, timedelta

from .models import Alert, Transaction
from .monitor import Monitor, Thresholds
from .triage import History

VERSION = 1


def _ts(x):
    return None if x is None else x.isoformat()


def _dt(x):
    return None if x is None else datetime.fromisoformat(x)


def _txn(d: dict) -> Transaction:
    return Transaction(**{**d, "ts": datetime.fromisoformat(d["ts"])})


def snapshot(monitor: Monitor, history: History) -> dict:
    """The live state as plain JSON-able data."""
    txns = {t.txn_id: t for t in history.by_id.values()}
    for recent in monitor._recent.values():
        txns.update((t.txn_id, t) for t in recent)
    return {
        "version": VERSION,
        "transactions": [{**asdict(t), "ts": t.ts.isoformat()} for t in txns.values()],
        "monitor": {
            "thresholds": {
                f.name: (v.total_seconds() if isinstance(v, timedelta) else v)
                for f in fields(Thresholds) for v in [getattr(monitor.t, f.name)]
            },
            "recent": {a: [t.txn_id for t in q] for a, q in monitor._recent.items() if q},
            "known_senders": {a: sorted(s) for a, s in monitor._known_senders.items() if s},
            "last_alert": [[a, typ, _ts(ts)] for (a, typ), ts in monitor._last_alert.items()],
            "last_ts": _ts(monitor._last_ts),
            "alerts": [{**asdict(a), "detected_at": _ts(a.detected_at)} for a in monitor.alerts],
        },
        "history": {
            "retain": None if history.retain is None else history.retain.total_seconds(),
            "order": [t.txn_id for t in history._order] if history.retain is not None else
                     [t.txn_id for acct in history.by_account.values() for t in acct],
            "paid_evicted": [[a, c, n] for (a, c), n in history._paid_evicted.items()],
            "payers": {r: [[_ts(ts), a] for ts, a in v] for r, v in history._payers.items()},
            "pinned": sorted(history._pinned),
            "horizon": _ts(history._horizon),
            "last_ts": _ts(history._last_ts),
        },
    }


def restore(state: dict) -> tuple[Monitor, History]:
    if state.get("version") != VERSION:
        raise ValueError(f"snapshot version {state.get('version')} is not {VERSION}")
    txns = {d["txn_id"]: _txn(d) for d in state["transactions"]}

    m = state["monitor"]
    th = {
        f.name: (timedelta(seconds=m["thresholds"][f.name]) if f.type in ("timedelta", timedelta)
                 else m["thresholds"][f.name])
        for f in fields(Thresholds)
    }
    monitor = Monitor(Thresholds(**th))
    monitor._recent = defaultdict(deque, {a: deque(txns[i] for i in ids) for a, ids in m["recent"].items()})
    monitor._known_senders = defaultdict(set, {a: set(s) for a, s in m["known_senders"].items()})
    monitor._last_alert = {(a, typ): _dt(ts) for a, typ, ts in m["last_alert"]}
    monitor._last_ts = _dt(m["last_ts"])
    monitor.alerts = [Alert(**{**a, "detected_at": _dt(a["detected_at"])}) for a in m["alerts"]]

    h = state["history"]
    history = History(retain=None if h["retain"] is None else timedelta(seconds=h["retain"]))
    order = sorted((txns[i] for i in h["order"]), key=lambda t: t.ts)  # stable: ties keep stream order
    for t in order:
        history.by_id[t.txn_id] = t
        history.by_account[t.account_id].append(t)
        history._ts[t.account_id].append(t.ts)
    if history.retain is not None:
        history._order = deque(txns[i] for i in h["order"])
    for i in h["pinned"]:
        history.by_id[i] = txns[i]
    history._pinned = set(h["pinned"])
    history._paid_evicted = {(a, c): n for a, c, n in h["paid_evicted"]}
    history._payers = defaultdict(list, {r: [(_dt(ts), a) for ts, a in v] for r, v in h["payers"].items()})
    history._horizon = _dt(h["horizon"])
    history._last_ts = _dt(h["last_ts"])
    return monitor, history


def save(path, monitor: Monitor, history: History, extra: dict | None = None) -> None:
    """Write the state, plus `extra` (the API's decisions and dispositions), atomically."""
    tmp = f"{path}.tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({**snapshot(monitor, history), "extra": extra or {}}, f, separators=(",", ":"))
    os.replace(tmp, path)  # a crash mid-write leaves the previous snapshot, not half of this one


def load(path) -> tuple[Monitor, History, dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        state = json.load(f)
    return (*restore(state), state.get("extra", {}))
