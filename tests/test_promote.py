"""The promotion gate: a retrain goes live only if it still catches what investigators confirmed."""

import pytest

from amlwatch.evaluate import labelled_alerts
from amlwatch.feedback import simulate
from amlwatch.models import PASS_THROUGH
from amlwatch.promote import check_promotion
from amlwatch.triage import Triage


@pytest.fixture(scope="module")
def live_and_confirmed():
    rows = labelled_alerts(range(11, 13))
    live = Triage().fit(rows)
    live.margin = 0.15
    return live, [(a, h) for a, h, real in rows if real]


def test_identical_candidate_is_promoted(live_and_confirmed):
    live, confirmed = live_and_confirmed
    check = check_promotion(live, Triage.from_dict(live.to_dict()), confirmed)
    assert check.promote and check.candidate_missed == check.live_missed and not check.newly_missed


def test_candidate_that_stops_queueing_a_typology_is_blocked(live_and_confirmed):
    live, confirmed = live_and_confirmed
    candidate = Triage.from_dict(live.to_dict())
    candidate.base[PASS_THROUGH] = 2.0  # no score reaches this: every pass-through alert suppressed
    check = check_promotion(live, candidate, confirmed)
    kept = sum(live.keep(a, h) for a, h in confirmed if a.typology == PASS_THROUGH)
    assert not check.promote
    assert check.newly_missed == {PASS_THROUGH: kept}
    assert "keep the live model" in check.reason()


def test_tolerance_allows_a_small_slip(live_and_confirmed):
    live, confirmed = live_and_confirmed
    candidate = Triage.from_dict(live.to_dict())
    candidate.base[PASS_THROUGH] = 2.0
    lost = check_promotion(live, candidate, confirmed).newly_missed[PASS_THROUGH]
    assert check_promotion(live, candidate, confirmed, tolerance=lost / len(confirmed)).promote


@pytest.fixture(scope="module")
def shortcut_world():
    """A cut-down README run: investigators wave through one-wire pass-through from month 2."""
    start_rows = labelled_alerts(range(11, 13))
    start = Triage().fit(start_rows)
    start.margin = 0.15
    kw = dict(
        months=3, disguised=1.0, seeds_per_month=2, test_seeds=(7, 1), start=start, initial=start_rows,
        window=1, mislabel="shortcut", mislabel_from=2,
    )
    return {"always": simulate("queue_and_sample", **kw), "gated": simulate("queue_and_sample", gate=0.01, **kw)}


def test_shortcut_closes_real_cases(shortcut_world):
    runs = shortcut_world["always"]
    assert runs[0].closed_wrongly == 0 and runs[1].closed_wrongly > 0


def test_gate_blocks_the_shortcut_and_holds_recall(shortcut_world):
    always, gated = shortcut_world["always"], shortcut_world["gated"]
    assert all(m.promoted for m in always)
    assert not gated[-1].promoted
    assert gated[-1].test_pass_through_kept > always[-1].test_pass_through_kept


def test_unknown_mislabel_is_rejected():
    with pytest.raises(ValueError):
        simulate("queue_and_sample", mislabel="vibes")
