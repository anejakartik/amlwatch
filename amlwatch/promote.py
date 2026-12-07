"""Promotion gate: a retrained model goes live only if it still catches what investigators confirmed.

Retraining on a rolling window of dispositions forgets. If investigators start closing a
pattern as benign (a shortcut, a policy misread, a backlog), the window soon holds nothing
but those closures, and the retrained model learns to suppress the pattern. The
below-the-line sample doesn't help: the sample only reviews alerts triage suppressed, and
these were queued.

The gate keeps what the window drops: every alert investigators ever confirmed as
suspicious. Before a candidate replaces the live model, both score that set, and the
candidate may miss at most `tolerance` (as a share of the set) more of it than the live
model does. Run `python -m amlwatch.promote` for the comparison in the README.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import Alert
from .triage import History, Triage

TOLERANCE = 0.01


@dataclass
class PromotionCheck:
    confirmed: int  # confirmed suspicious alerts the two models were scored on
    live_missed: int
    candidate_missed: int
    tolerance: float
    newly_missed: dict[str, int] = field(default_factory=dict)  # per typology: live keeps, candidate suppresses

    @property
    def promote(self) -> bool:
        return self.candidate_missed <= self.live_missed + self.tolerance * self.confirmed

    def reason(self) -> str:
        verdict = "promote" if self.promote else "keep the live model"
        lost = ", ".join(f"{n} {typ}" for typ, n in sorted(self.newly_missed.items()) if n) or "none"
        return (
            f"{verdict}: of {self.confirmed} confirmed cases the live model misses {self.live_missed}, "
            f"the candidate {self.candidate_missed} (allowed {self.tolerance:.0%} more); newly missed: {lost}"
        )


def check_promotion(
    live: Triage, candidate: Triage, confirmed: list[tuple[Alert, History]], tolerance: float = TOLERANCE
) -> PromotionCheck:
    live_missed = candidate_missed = 0
    newly: dict[str, int] = {}
    for alert, hist in confirmed:
        live_keeps, cand_keeps = live.keep(alert, hist), candidate.keep(alert, hist)
        live_missed += not live_keeps
        candidate_missed += not cand_keeps
        if live_keeps and not cand_keeps:
            newly[alert.typology] = newly.get(alert.typology, 0) + 1
    return PromotionCheck(len(confirmed), live_missed, candidate_missed, tolerance, newly)


def main() -> None:
    """Print the promotion-gate comparison in the README (takes several minutes)."""
    from .feedback import simulate

    print("Queue + 10% sample retraining on the last 2 months of dispositions, half of pass-through disguised.")
    print("backlog: in months 3-4 investigators close half of real pass-through alerts unreviewed.")
    print("shortcut: from month 3 they close every one-wire pass-through alert as a home purchase.\n")
    for mislabel in ("backlog", "shortcut"):
        for gate in (None, TOLERANCE):
            print(f"{mislabel}, {'gated' if gate else 'always promote'}")
            print("  month  closed wrongly  promoted  test: pass-through caught  real caught  queue")
            for r in simulate("queue_and_sample", months=8, window=2, mislabel=mislabel, gate=gate):
                print(
                    f"  {r.month:5}  {r.closed_wrongly:14}  {'yes' if r.promoted else 'no':>8}  "
                    f"{r.test_pass_through_kept:>17} of {r.test_pass_through}  "
                    f"{r.test_real_kept:>5} of {r.test_real}  {r.test_queued:5}"
                )
            print()


if __name__ == "__main__":
    main()
