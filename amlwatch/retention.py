"""Bounded state: a live History that holds weeks of transactions, not everything ever seen.

The API used to keep every transaction it ingested, so memory grew with time. The rules
only look back 7 days and the features 30 days before an alert's evidence, so a live
History needs RETAIN (37 days) of raw transactions. One feature looks further back:
source of funds counts every time the customer paid the counterparty, ever. Dropping old
transactions outright would quietly lower that count for customers who saved into a
brokerage months ago, so evicted payments go into a per-(account, counterparty) counter.

`compare` streams a long synthetic dataset three ways (keep everything, drop old
transactions, drop them but keep the counter) and checks every alert's features and
triage decision against the keep-everything run. Run `python -m amlwatch.retention` for
the README table.
"""

from __future__ import annotations

import copy
import gc
import tracemalloc
from dataclasses import dataclass

from .generator import generate
from .monitor import Monitor
from .train import MODEL_PATH
from .triage import RETAIN, History, Triage, features

DAYS = 365
SEEDS = (7, 1, 2, 3, 4, 5)


class DropOnly(History):
    """Drops old transactions and forgets them: what a plain time-to-live would do."""

    def payments_before(self, account: str, counterparty: str, when) -> int:
        return super().payments_before(account, counterparty, when) - self._paid_evicted.get((account, counterparty), 0)


@dataclass
class Run:
    name: str
    held: int  # raw transactions held at the end of the stream, pinned evidence included
    peak: int  # most held at any point
    alerts: int
    features_differ: int  # alerts whose features differ from the keep-everything run
    decisions_differ: int
    queued_extra: int  # of those, alerts queued here but suppressed with full history
    real_lost: int  # real cases queued with full history but suppressed here


def compare(seed: int, days: int = DAYS, triage: Triage | None = None) -> tuple[int, list[Run]]:
    """(transactions streamed, one Run per history kind) for one synthetic dataset."""
    triage = triage or Triage.load(MODEL_PATH)
    data = generate(seed=seed, days=days)
    out: dict[str, dict] = {}
    runs: list[Run] = []
    for name, hist in (("keep everything", History()), ("drop old", DropOnly(retain=RETAIN)),
                       ("drop old + counter", History(retain=RETAIN))):
        monitor, peak, seen = Monitor(), 0, {}
        for txn in data.transactions:
            hist.add(txn)
            for a in monitor.ingest(txn):
                hist.pin(a.evidence)
                real = a.typology in data.truth.get(a.account_id, set())
                seen[a.alert_id] = (features(a, hist), triage.keep(a, hist), real)
            peak = max(peak, len(hist))
        out[name] = seen
        full = out["keep everything"]
        differ = [k for k in seen if seen[k][1] != full[k][1]]
        runs.append(Run(
            name, len(hist), peak, len(seen),
            features_differ=sum(1 for k in seen if seen[k][0] != full[k][0]),
            decisions_differ=len(differ),
            queued_extra=sum(1 for k in differ if seen[k][1]),
            real_lost=sum(1 for k in differ if full[k][2] and not seen[k][1]),
        ))
    return len(data.transactions), runs


def memory(seed: int, days: int, retain=RETAIN) -> tuple[float, int, int]:
    """(MB, raw transactions held, customer-counterparty relationships) after streaming `days` days.

    Each transaction is copied as it's added, so the measurement includes the transactions the
    History holds and not the generator's list.
    """
    data = generate(seed=seed, days=days)
    evidence = [i for a in Monitor().run(data.transactions) for i in a.evidence]
    gc.collect()
    tracemalloc.start()
    hist = History(retain=retain)
    hist.pin(evidence)
    for txn in data.transactions:
        hist.add(copy.copy(txn))
    used, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return used / 1e6, len(hist), len(hist._paid_evicted)


def main() -> None:
    print(f"{DAYS} days of synthetic transactions per seed, streamed through the monitor and the shipped triage model.")
    print(f"Raw transactions are kept for {RETAIN.days} days in the bounded runs.\n")
    totals: dict[str, list[int]] = {}
    for seed in SEEDS:
        n, runs = compare(seed)
        print(f"seed {seed}: {n} transactions, {runs[0].alerts} alerts")
        for r in runs:
            print(f"  {r.name:19} held at end {r.held:7}  peak {r.peak:7}  features differ {r.features_differ:2}  "
                  f"decisions differ {r.decisions_differ}  (extra queued {r.queued_extra}, real lost {r.real_lost})")
            t = totals.setdefault(r.name, [0, 0, 0, 0, 0])
            for i, v in enumerate((r.held, r.alerts, r.features_differ, r.decisions_differ, r.real_lost)):
                t[i] += v
    print("\ntotal over seeds")
    for name, (held, alerts, fd, dd, lost) in totals.items():
        print(f"  {name:19} held {held:7}  alerts {alerts}  features differ {fd}  "
              f"decisions differ {dd}  real lost {lost}")
    print("\nmemory, seed 7 (tracemalloc)")
    for days in (60, 365, 730):
        (full_mb, full_n, rel), (mb, n, _) = memory(7, days, None), memory(7, days)
        print(f"  {days:3} days  keep everything {full_mb:5.1f} MB ({full_n:6} transactions)  "
              f"drop old + counter {mb:5.1f} MB ({n:5} transactions)  relationships {rel}")


if __name__ == "__main__":
    main()
