"""The retraining loop: what a model learns when its only labels come through its own filter."""

import pytest

from amlwatch.evaluate import labelled_alerts
from amlwatch.feedback import simulate
from amlwatch.generator import generate
from amlwatch.triage import Triage


def test_disguise_off_changes_nothing():
    a, b = generate(seed=3), generate(seed=3, disguised=0.0)
    assert a.transactions == b.transactions and a.truth == b.truth


def test_disguised_cases_look_like_home_purchases():
    data = generate(seed=3, disguised=1.0)
    for acct, typs in data.truth.items():
        if "pass_through" in typs:
            wires_out = [
                t.counterparty_id for t in data.transactions
                if t.account_id == acct and t.direction == "out" and t.channel == "wire"
            ]
            assert wires_out == ["TITLE01"]


def _home_purchase_sources(data):
    """For each home purchase, the account and where the big wire in came from."""
    big_in = {
        t.account_id: t.counterparty_id for t in data.transactions
        if t.direction == "in" and t.channel == "wire" and t.amount >= 10_000
    }
    return {a: big_in[a] for a, kind in data.lookalikes.items() if kind == "home_purchase"}


def test_most_home_buyers_have_paid_into_the_source_before():
    paid_before = []
    for seed in (3, 4, 5):
        data = generate(seed=seed)
        for acct, src in _home_purchase_sources(data).items():
            paid_before.append(any(
                t.account_id == acct and t.counterparty_id == src and t.direction == "out" for t in data.transactions
            ))
    assert 0.5 < sum(paid_before) / len(paid_before) < 1.0  # most do; some move money from elsewhere


def test_disguised_sources_are_never_paid_only_sometimes_seasoned():
    data = generate(seed=3, disguised=1.0)
    for acct, typs in data.truth.items():
        if "pass_through" in typs:
            src = next(t.counterparty_id for t in data.transactions
                       if t.account_id == acct and t.direction == "in" and t.channel == "wire")
            assert not any(t.account_id == acct and t.counterparty_id == src and t.direction == "out"
                           for t in data.transactions)


@pytest.fixture(scope="module")
def small_world():
    """A cut-down version of the README run: smaller start model, fewer months, fewer seeds."""
    start_rows = labelled_alerts(range(11, 13))
    start = Triage().fit(start_rows)
    start.margin = 0.15
    kw = dict(months=2, disguised=1.0, seeds_per_month=2, test_seeds=(7, 1), start=start, initial=start_rows)
    return {p: simulate(p, **kw) for p in ("queue_only", "queue_and_sample")}


def test_queue_only_never_reviews_what_it_suppresses(small_world):
    assert all(m.sampled == 0 and m.estimated_suppressed_real is None for m in small_world["queue_only"])


def test_sampling_finds_hidden_cases_and_retraining_on_them_catches_more(small_world):
    queue, sampled = small_world["queue_only"], small_world["queue_and_sample"]
    assert any(m.sampled_real for m in sampled)  # the sample surfaced real cases triage had hidden
    assert sampled[-1].test_pass_through_kept > queue[-1].test_pass_through_kept


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError):
        simulate("retrain_on_vibes")
