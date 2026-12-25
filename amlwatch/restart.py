"""What a restart costs: three ways of coming back, against a stream that never stopped.

v0.8 bounded the live state to 37 days of transactions plus counts. A restart still loses
all of it. `compare` streams a synthetic year, stops it on `restart_day`, and brings the
monitor back three ways:

  cold      empty state, carry on from the next transaction
  replay    empty state, re-read the last 37 days (RETAIN) of the stream first, the usual
            "rewind the Kafka offset" fix, then carry on
  snapshot  restore what `snapshot.save` wrote at the moment of the stop

Every alert raised after the stop is matched against the uninterrupted run by account,
typology, time and evidence. Run `python -m amlwatch.restart` for the README table.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta

from .generator import generate
from .monitor import Monitor
from .retention import SEEDS
from .snapshot import restore, snapshot
from .train import MODEL_PATH
from .triage import RETAIN, History, Triage

DAYS = 365
RESTART_DAY = 180
WAYS = ("cold", "replay", "snapshot")


@dataclass
class Run:
    name: str
    alerts: int  # raised after the stop
    missed: int  # raised by the uninterrupted run, not here
    extra: int  # raised here, not by the uninterrupted run
    decisions_differ: int  # same alert, different triage decision
    real_missed: int  # real cases among `missed`, plus real cases suppressed here but queued there
    extra_queued: int  # extra alerts triage sent to an investigator
    reraised: int  # alerts raised again while replaying, for activity that had already alerted
    id_clashes: int  # alert ids that were already used before the stop


def _key(a):
    return a.account_id, a.typology, a.detected_at, tuple(a.evidence)


def _stream(monitor, history, txns, triage, truth, out=None):
    out = {} if out is None else out
    for txn in txns:
        history.add(txn)
        for a in monitor.ingest(txn):
            history.pin(a.evidence)
            out[_key(a)] = (a.alert_id, triage.keep(a, history), a.typology in truth.get(a.account_id, set()))
    return out


def compare(seed: int, days: int = DAYS, restart_day: int = RESTART_DAY, triage: Triage | None = None) -> list[Run]:
    triage = triage or Triage.load(MODEL_PATH)
    data = generate(seed=seed, days=days)
    txns, truth = data.transactions, data.truth
    stop = txns[0].ts.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=restart_day)
    cut = next(i for i, t in enumerate(txns) if t.ts >= stop)
    before, after = txns[:cut], txns[cut:]

    monitor, history = Monitor(), History(retain=RETAIN)
    prior = _stream(monitor, history, before, triage, truth)
    used_ids = {v[0] for v in prior.values()}
    state = json.loads(json.dumps(snapshot(monitor, history)))  # through JSON, as it would be on disk
    full = _stream(monitor, history, after, triage, truth)

    runs = []
    for way in WAYS:
        reraised = 0
        if way == "snapshot":
            m, h = restore(state)
        else:
            m, h = Monitor(), History(retain=RETAIN)
            if way == "replay":
                window = [t for t in before if t.ts >= stop - RETAIN]
                replayed = _stream(m, h, window, triage, truth)
                reraised = sum(1 for k in replayed if k in prior)
        got = _stream(m, h, after, triage, truth)
        shared = full.keys() & got.keys()
        missed = full.keys() - got.keys()
        extra = got.keys() - full.keys()
        differ = [k for k in shared if got[k][1] != full[k][1]]
        runs.append(Run(
            way, len(got), len(missed), len(extra), len(differ),
            real_missed=sum(1 for k in missed if full[k][2] and full[k][1])
            + sum(1 for k in differ if full[k][2] and full[k][1]),
            extra_queued=sum(1 for k in extra if got[k][1]),
            reraised=reraised,
            id_clashes=sum(1 for v in got.values() if v[0] in used_ids),
        ))
    return runs


def main() -> None:
    triage = Triage.load(MODEL_PATH)
    totals: dict[str, list[int]] = {}
    base = 0
    for seed in SEEDS:
        for r in compare(seed, triage=triage):
            row = [r.alerts, r.missed, r.extra, r.decisions_differ, r.real_missed, r.extra_queued, r.reraised,
                   r.id_clashes]
            totals[r.name] = [a + b for a, b in zip(totals.get(r.name, [0] * len(row)), row)]
            if r.name == "snapshot":
                base += r.alerts - r.extra + r.missed
    print(f"Restart on day {RESTART_DAY} of {DAYS}, seeds {SEEDS}; {base} alerts after the stop without a restart\n")
    print("  restart    alerts  missed  extra  decisions differ  real missed  extra queued  re-raised  id clashes")
    for name, (n, mi, ex, dd, rm, eq, rr, ic) in totals.items():
        print(f"  {name:9} {n:7} {mi:7} {ex:6} {dd:17} {rm:12} {eq:13} {rr:10} {ic:11}")


if __name__ == "__main__":
    main()
