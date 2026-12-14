"""Bounded live state: old transactions age out without changing any alert's features."""

from datetime import timedelta

import pytest

from amlwatch.models import Alert
from amlwatch.retention import compare
from amlwatch.triage import RETAIN, History, features


def test_old_transactions_age_out_but_payments_are_still_counted(mk):
    old = mk(0, "out", 500, "ach", counterparty="BRK01")
    later = [mk(24 * d, "in", 50, "card", counterparty="MER") for d in range(1, 60)]
    hist = History([old, *later], retain=RETAIN)
    assert old.txn_id not in hist.by_id
    assert len(hist) == sum(1 for t in later if t.ts >= later[-1].ts - RETAIN)
    assert hist.payments_before("ACC1", "BRK01", later[-1].ts) == 1


def test_pinned_evidence_stays_readable(mk):
    first = mk(0, "in", 9000, "cash", counterparty="CASH")
    later = [mk(24 * d, "in", 50, "card", counterparty="MER") for d in range(1, 60)]
    hist = History(retain=RETAIN)
    hist.add(first)
    hist.pin([first.txn_id])
    for t in later:
        hist.add(t)
    assert hist.by_id[first.txn_id] is first
    assert hist.account_between("ACC1", later[-1].ts - timedelta(days=1), later[-1].ts + timedelta(hours=1))


def test_asking_about_dropped_time_raises(mk):
    txns = [mk(24 * d, "in", 50, "card", counterparty="MER") for d in range(60)]
    hist = History(txns, retain=RETAIN)
    with pytest.raises(ValueError):
        hist.account_between("ACC1", txns[0].ts, txns[-1].ts)


def test_features_match_full_history_for_a_home_buyer(mk):
    """Saved into the brokerage 90 days before the purchase: source of funds still sees it."""
    saving = mk(0, "out", 1500, "ach", counterparty="BRK07")
    filler = [mk(24 * d, "out", 40, "card", counterparty="MER") for d in range(1, 90)]
    down = mk(24 * 90, "in", 60000, "wire", counterparty="BRK07")
    title = mk(24 * 91, "out", 58000, "wire", counterparty="TITLE01")
    txns = [saving, *filler, down, title]
    alert = Alert("A1", "ACC1", "pass_through", title.ts, [down.txn_id, title.txn_id])
    assert features(alert, History(txns, retain=RETAIN)) == features(alert, History(txns))
    assert features(alert, History(txns, retain=RETAIN))[-1] > 0


def test_a_long_stream_decides_every_alert_the_same():
    n, (full, drop_only, bounded) = compare(seed=7, days=150)
    assert n > 0 and full.alerts > 0
    assert bounded.features_differ == 0 and bounded.decisions_differ == 0
    assert bounded.held < full.held / 2
    assert drop_only.features_differ > 0  # the counter is doing real work
