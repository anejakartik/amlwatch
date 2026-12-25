# amlwatch

**Streaming anti-money-laundering (AML) transaction monitoring, with SAR narrative drafts that can't
state a number the transactions don't support.**

Banks monitor every transaction for laundering patterns, and when an alert holds up, an
investigator writes a Suspicious Activity Report (SAR). The narrative section (who did what, when, how
much, and why it looks suspicious) is written by hand, and it's an obvious job for an LLM. It's
also a risky one: a fluent paragraph with one wrong amount or date is worse than no draft.

amlwatch does both halves:

1. **Monitor:** transactions stream in one at a time and three typology rules run incrementally
   per account, so an alert fires on the transaction that completes a pattern, not in a nightly batch.
2. **Draft:** a SAR narrative is drafted for the alert (deterministic template, or Claude), and is only
   marked `ready` if every sentence cites the transactions it relies on and every amount and date in
   it matches those transactions. Anything else goes back as `needs_review`, with the failing sentences.

All data is synthetic. No real customer data exists anywhere in this repo.

## Quickstart (no API key)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python demo.py
```

```
Detection over 6 synthetic datasets (155,690 transactions, scored per account)

typology       injected  alerts  recall  precision  FPs on look-alikes
structuring          46      70    1.00       0.66          24 of 24
pass_through         44      88    1.00       0.50          44 of 44
fan_in               41      86    1.00       0.48          45 of 45

Triage on the same datasets, per alert (fitted on seeds 11-15, margin 0.25 from 40 validation seeds)

typology        alerts  kept  real cases kept       precision
structuring         74    53         46 of 46     0.62 -> 0.87
pass_through        88    45         44 of 44     0.50 -> 0.98
fan_in             245    57         41 of 41     0.17 -> 0.72
all                407   155        131 of 131    62% fewer alerts
Recall check on seeds 300-319, never fitted or calibrated on: missed 3 of 496 real cases

Streamed the same datasets through the live path: 407 of 407 alerts got exactly the features the offline numbers above were computed from
```

…followed by a SAR draft for a structuring alert, and the same draft with one deposit amount nudged by
$50, which the validator rejects.

## What it detects

| Typology | Rule (defaults, all configurable) | Why it matters |
| --- | --- | --- |
| `structuring` | ≥ 3 cash deposits of $8,000–$9,999.99 within 7 days, totalling > $10,000 | Each deposit stays under the $10,000 Currency Transaction Report threshold; together they don't |
| `pass_through` | One inbound ≥ $10,000, with ≥ 90% of it sent back out (non-card) within 48h | The account moves money instead of holding it |
| `fan_in` | ≥ 10 distinct, previously unseen senders within 3 days | Many unrelated payers converging on one account: a collection or mule pattern |

### How to read those numbers

Every injected case is caught, and **roughly half the pass-through and fan-in alerts are
legitimate customers.** That's on purpose. The generator plants legitimate look-alikes next to the
laundering patterns:

- **home purchases**, where a transfer arrives from a brokerage and a wire leaves for a title company
  the next day (looks like pass-through)
- **small businesses** getting steady payments from many customers (looks like fan-in)
- **cash-heavy businesses** depositing takings every couple of days (looks like structuring)

A monitor tested only against clean negatives looks far better than it is. High recall with a heavy
false-positive load is what rules-based transaction monitoring looks like in practice, and it's the
problem triage goes after (below).

The background population here is cleaner than real retail data, so treat the precision numbers as
an upper bound for these rules, not a benchmark.

## Triage (v0.2)

The rules stay as they are, so they keep catching everything. Triage scores each alert and
suppresses the ones that look like known-legitimate behavior. A suppressed alert is still logged; it
just isn't put in front of an investigator.

**Model.** One small logistic regression per typology (`amlwatch/triage.py`, pure Python), trained on
alert outcomes. Here the generator's ground truth stands in for investigator dispositions.

**Features: only what the bank has when the alert fires, and never a counterparty's name.**

| Typology | Features |
| --- | --- |
| `structuring` | cash deposits in the 30 days before the pattern, deposits in the pattern, total vs. the CTR threshold |
| `pass_through` | number of outbound legs, how many *other* customers had already paid the destination, days to the first outbound, out/in ratio; since v0.5, how many times the customer had paid *into* the source before |
| `fan_in` | distinct senders in the 30 days before the burst, distinct senders in the burst, mean amount |

The synthetic counterparties are named by kind (`TITLE01`, `BRK..`, `CUS..`), so a model allowed to
read ids would learn the generator, not the behavior. A test renames every counterparty and checks
the features don't change.

**Threshold: recall first.** Each typology's threshold starts just under the lowest-scoring real case
in training. That alone isn't enough: on new data a real case can score a little lower than anything
the model was fitted on. So the margin below it is picked on a separate validation set (the smallest
that keeps every real validation case), and the numbers above come from a third set of seeds the
model never saw. Fit on 11-15, margin from 40 validation seeds (16-25 and 31-60, since v0.6), report on
the demo's seeds, then check recall on seeds 300-319 before the model ships.

**What it gets right, and what it can't do.** (The bullets below describe the v0.2 model, which
kept 130 of 131. v0.5 dropped to 129 and v0.6 is back to 131; both are explained below.)

- Precision is scored **per alert**, because that's the investigator's workload. Per alert, fan-in
  precision before triage was 0.17, not the 0.48 per-account figure above, because a small
  business re-alerts every week once the cooldown runs out.
- **Every false positive it keeps on structuring and fan-in is a customer the bank had known for
  less than a week.** The features ask "is this normal for this customer?", and for a brand-new
  customer there's no answer. Every account in the synthetic data opens on day 0, so this
  cold-start effect is exaggerated here, but it's real: new accounts are exactly where a bank knows
  the least.
- **It missed one real case out of 131.** The case was a pass-through with one outbound wire, sent 1.5 days
  later to a destination no other customer had paid. With these features that's the same as a
  home purchase through a title company nobody at the bank has used before. On these seeds, lowering the
  threshold far enough to catch it would cost one extra false alert, but that's hindsight: a threshold
  moved after looking at the test set makes the test result meaningless. The real fix is better
  features, such as whether the destination is a registered business, which this synthetic data
  doesn't have.
- Of the 27 false positives it keeps, 23 are on customers known for under a week; the other 4 are home
  purchases.

## Triage in the stream (v0.3)

The v0.2 numbers come from an offline evaluation. A bank can't use a model that only works offline: it
runs on alerts as they fire, and every alert it hides has to be explainable later. v0.3 runs triage
live, as part of ingestion in the API.

**Same features live as offline.** The offline evaluation builds an index of the whole dataset,
future included, and queries it as of each alert. Live, there is only what has arrived so far. If a
feature quietly read even one transaction past the alert, the offline numbers would be better than
anything the stream could reproduce. `online_parity()` streams every demo dataset through the live
path and compares features alert by alert: 407 of 407 identical. A test also plants a feature that
looks one day ahead and checks that the parity check catches it.

**Every decision is a record.** Each alert gets a triage decision when it fires, stored next to it (features rounded here):

```json
{
  "model_version": "triage-8847065b49ed",
  "queued": false,
  "score": 0.0434,
  "threshold": 0.5198,
  "reason": "suppressed: score 0.043 < threshold 0.520; biggest push down: times_paid_source_before",
  "features": {"out_legs": 1, "dest_paid_by_other_customers": 0.0, "days_to_first_out": 1.391,
               "out_ratio": 0.922, "times_paid_source_before": 1.099},
  "contributions": {"times_paid_source_before": -1.569, "days_to_first_out": -1.45, "out_legs": -0.951,
                    "out_ratio": -0.355, "dest_paid_by_other_customers": 0.97}
}
```

That one is a home purchase: a single wire out, 1.4 days after the money arrived, from a brokerage the
customer had paid into twice before (`times_paid_source_before` is log(1 + count)). The model version is
a hash of the model's parameters, so a version names exactly one model. `Triage.replay(decision)`
recomputes the score from the logged inputs, and refuses if the decision came from a different
version. A model file whose feature list doesn't match what the code computes is refused at load.

**The shipped model is reproducible.** `amlwatch/triage_model.json` is what `python -m amlwatch.train`
writes (fit on seeds 11-15, margin from the validation seeds), and a test retrains it and compares, so a stale
model file fails CI.

**Suppressed alerts are sampled, not deleted.** In production there's no ground truth to score
against, so the only way to learn what triage hides is to have people review a random sample of what
it suppressed ("below-the-line" testing). `GET /suppressed/sample?n=&seed=` draws one, reproducibly.
The sample size matters: on the demo seeds triage hides 255 alerts, two of them real, so a 10% sample
has about a 1 in 5 chance of finding either. How much to sample is a risk decision, not an engineering one.

## Retraining on investigator decisions (v0.4)

The numbers in this section are v0.4's, before the source-of-funds features; `git checkout v0.4.0`
reproduces them. v0.5 below reruns the same experiment.

In production the only labels are what investigators decide, and they only see what triage
queued. A model retrained on those labels is learning from its own filter: a laundering pattern
that starts scoring under the threshold never gets reviewed, never becomes a training example, and
the next model hides it too.

`python -m amlwatch.feedback` replays that loop. Launderers adapt to whatever gets through, so half
of the pass-through cases are now dressed up as home purchases: one wire out to a title company, a
day or so after the money arrives (`generate(disguised=0.5)`; the default of 0 leaves every earlier
dataset unchanged). Each month the current model decides, investigators label what they see, and
the model is retrained on everything labelled so far. After each month it's scored on the demo
seeds, which hold 45 real pass-through cases.

| | Pass-through cases caught (of 45) | Alerts queued |
| --- | --- | --- |
| Shipped model, never retrained | 24 | 140 |
| Retrained on the queue only, after 6 months | 27 | 141 |
| Retrained on the queue + a 10% sample of suppressed alerts, after 1 month | 43 | 190 |
| Same, after 2 months | 45 | 195 |

- **Retraining on the queue alone barely moves.** In month 1 triage hid 275 alerts, 23 of them
  real. None were reviewed, so none were learned from, then or in any later month.
- **The below-the-line sample is what finds them.** The month-1 sample reviewed 25 suppressed
  alerts and found 2 real ones. Scaled up, that's an estimate of 22 hidden cases; the true number
  was 23. Retraining on those two labels was enough to pull the threshold down over the whole
  disguised pattern. The estimate is noisy at this size: in month 3 it said 8 when there were 3.
- **Catching them costs investigator time.** The disguised cases look like home purchases, so the
  model now queues more real home purchases too: 195 alerts instead of 140 for 141 real cases
  (precision 0.86 → 0.72). Better features (where did the money come from?) are the real fix.
- **The textbook correction did worse here.** Counting each sampled alert 10 times (1/sample rate)
  is the standard way to un-bias a sampled training set, and it recovered more slowly: 38 of 45
  after month 1, 45 only by month 4. It also counts the sampled *legitimate* alerts 10 times,
  which pushes scores in that region down. With a threshold set to keep every real case, an
  unbiased probability isn't the goal. Across three sampling seeds the unweighted version reached
  42–44 of 45 after one month; the weighted one 34–38.

The API records those labels. `POST /alerts/{id}/disposition` stores an investigator's outcome with
the model version they were looking at and **which population it came from**: the queue, or
below-the-line review of a suppressed alert. `/metrics` turns the below-the-line labels into an
estimate of what triage is missing.

## Source of funds (v0.5)

v0.4 ended with the disguised cases caught, but at a price: they look like home purchases, so the
model queued real home purchases too, 195 alerts instead of 140. What actually differs is where the
money came from. A buyer's down payment comes back from a brokerage they've been paying into; a
launderer's arrives from a stranger.

The generator now gives three in four home buyers that history (a few transfers into the brokerage
before the purchase; the rest move money in from a bank this one has never seen), and 30% of
disguised launderers season their source with one to three small transfers *in* before the big
wire. Those extra transactions come from a separate random stream, so no existing transaction
changes: with v0.4's features every v0.4 number reproduces exactly, and the shipped v0.4 model
retrains to the same version hash.

Triage gets one new pass-through feature: how many times the customer had paid *into* the source
before the money came back. Rerunning `python -m amlwatch.feedback`:

| | v0.4: caught (of 45) | v0.4: alerts | v0.5: caught (of 45) | v0.5: alerts |
| --- | --- | --- | --- | --- |
| Shipped model, never retrained | 24 | 140 | 24 | 135 |
| Queue only, after 6 months | 27 | 141 | 26 | 134 |
| Queue + 10% sample, after 1 month | 43 | 190 | 45 | 164 |
| Same, after 2 months | 45 | 195 | 45 | 162 |

- **Catching the disguised cases now costs 33 fewer alerts** (162 instead of 195). Across three
  sampling seeds, v0.5 caught all 45 by month 2 every time, at 161–162 alerts; v0.4 also caught all
  45, at 190–195.
- **The feature I almost shipped could be gamed.** The first version also used how long the customer
  had known the source, counting transfers in either direction. Launderers who seasoned their source
  looked like long-standing relationships, and on two of three sampling seeds retraining stalled at
  40 of 45. Money *received* from a source is cheap to fake; money *paid into* it isn't. Dropping the
  first feature fixed it.
- **Retraining on the queue alone is still stuck** (26 of 45 after six months). Better features don't
  help a model learn about cases nobody reviews.
- **The remaining disguised-case cost is honest buyers with no history.** One in four buyers moves the
  money from another bank, and to these features they look exactly like a launderer. Telling them
  apart needs data this generator doesn't have, such as whether the source is a registered institution.
- **The textbook weighting no longer lags** (44 of 45 after month 1, 45 by month 3; v0.4: 38, then 45
  by month 4), probably because with most honest buyers separated there are fewer legitimate
  look-alikes in the sample for the 10× weight to inflate.
- **The month-1 estimate overshot:** the sample found 6 real cases in 25, which scales to 67 hidden;
  the true number was 24. One month of a 10% sample is a wide estimate.

**What it cost elsewhere.** The demo's triage line went from 130 of 131 real cases kept to 129. The
structuring model didn't change; its threshold did. The margin is one number shared by every
typology, picked as the smallest that keeps every real validation case. In v0.4 a low-scoring
pass-through case forced it to 0.15, and structuring got that cushion for free. With source of funds
that pass-through case scores higher, the margin drops to 0.00, and one structuring case on the demo
seeds falls just under. Setting it back to 0.15 by hand would keep 131 of 131 here, but that's tuning
on the test set. The real problem is that five validation seeds are too few to set a recall-first
threshold: on fresh seeds 26-30, v0.4 misses 2 of 138 real cases and v0.5 misses 4. That's next on the
roadmap.

## How many validation seeds? (v0.6)

v0.5 ended with an admission: the threshold margin comes from five validation seeds, and on fresh
seeds the model missed more real cases than the demo showed. v0.6 measures that instead of guessing.

The margin is picked as the smallest that keeps every real case in validation. That's a promise
about the validation set, not about new data. With no misses out of *n* real cases, all you can say
is that the miss rate is probably under about 3/*n* (the "rule of three"). Five seeds hold about 100
real cases, so "kept every one" allows a miss rate of up to 3%.

The obvious fix was one margin per typology, since the shared margin let structuring ride on a
cushion that pass-through needed. Four options, scored on 100 seeds nothing was fitted or calibrated
on (200-299), then confirmed on another 100 (300-399):

| Margin | Validation seeds | Missed, seeds 200-299 | Missed, seeds 300-399 | Alerts kept (300-399) |
| --- | --- | --- | --- | --- |
| Shared (v0.5) | 5 | 31 of 2,369 | 36 of 2,474 | 2,752 |
| Per typology | 5 | 31 of 2,369 | 36 of 2,474 | 2,752 |
| Per typology | 40 | 8 of 2,369 | 13 of 2,474 | 2,798 |
| **Shared (v0.6)** | **40** | **4 of 2,369** | **6 of 2,474** | **2,812** |

- **More validation seeds did most of the work.** 40 seeds hold about 320 real cases per typology,
  enough to contain the low-scoring ones that five seeds missed.
- **Per-typology margins made it worse.** Structuring kept all 320 of its validation cases at margin
  0.00, so it got no cushion, and then missed 8 of 862 on seeds 300-399. Zero misses in 320 bounds
  the miss rate at about 0.9%; it came in at 0.9%. The shared margin (0.25, set by pass-through)
  happens to cover structuring's tail too.
- **The cost is about 2% more alerts** (2,812 kept instead of 2,752 on seeds 300-399). On the demo
  seeds: 155 kept instead of 152, and 131 of 131 real cases instead of 129.
- **Retraining is a little more expensive.** With the wider margin, queue + 10% sample still catches all
  45 disguised cases by month 2, at 170 alerts (v0.5: 162). Queue-only retraining is still stuck at
  27-29 of 45.
- **The shared margin is not a principle.** It works here because pass-through's tail is the widest.
  A typology with a wider tail would set it for everyone, and a narrower one would get a cushion it
  doesn't need. A per-typology margin with a stated miss-rate target and a validation set big enough
  to back it would be the principled version.

`demo.py` now prints a recall check on seeds 300-319, and a test fails if the shipped model misses
more than 1% there (v0.6: 3 of 496; the v0.5 margin missed 12).

## Promotion gate (v0.7)

v0.4 retrains on whatever investigators decide. That assumes their decisions are right. v0.7 asks
what happens when they're systematically wrong, and adds a check before a retrained model goes live.

Two ways investigators get it wrong, replayed month by month with queue + 10% sample retraining on
the **last two months** of dispositions (a rolling window, as a scheduled retraining job would use):

- **backlog:** in months 3-4, half of the real pass-through alerts in the queue are closed
  unreviewed. Random errors.
- **shortcut:** from month 3, every pass-through alert with one wire out is closed as a home
  purchase. A rule of thumb, applied consistently, that happens to be exactly how the disguised cases
  look.

Pass-through cases caught on the demo seeds (`python -m amlwatch.promote`):

| Month | Backlog, always promote | Shortcut, always promote | Shortcut, gated |
| --- | --- | --- | --- |
| 2 | 45 of 45 | 45 of 45 | 45 of 45 |
| 3 | 45 of 45 | 45 of 45 | 45 of 45 |
| 4 | 45 of 45 | **14 of 45** | 45 of 45 (blocked) |
| 5 | 45 of 45 | 41 of 45 | 45 of 45 (blocked) |
| 6 | 45 of 45 | 39 of 45 | 45 of 45 (blocked) |
| 7 | 45 of 45 | **14 of 45** | 45 of 45 (blocked) |
| 8 | 45 of 45 | 26 of 45 | 45 of 45 (blocked) |

- **Random errors wash out.** 40 real cases closed wrongly in the backlog changed nothing: the
  threshold sits at the lowest-scoring real case in training, and one correct label is enough to hold it.
  Retraining on everything since launch (the v0.4 setup) shrugged off the shortcut too, for the same reason.
- **A consistent shortcut doesn't, once the window forgets.** Month 3 still trained on month 2's
  correct labels. By month 4 the window held only shortcut closures, and the retrained model learned
  that one wire to a title company means a home purchase.
- **The below-the-line sample can't catch it.** The sample reviews what triage suppressed; these
  alerts were queued, and the mistake was made on the queue. It only helps after the broken model
  starts suppressing them (month 5), and then the shortcut breaks it again.
- **The gate keeps what the window drops.** Every alert investigators ever confirmed as suspicious
  goes into a regression set. A candidate may miss at most 1% of that set more than the live model
  does (`amlwatch.promote.check_promotion`). The month-4 candidate would have dropped 41 of 453
  confirmed cases, all pass-through, and was blocked; so was every later one.

What the gate doesn't do:

- **It protects the model, not the decisions.** Investigators kept closing real cases (16 to 30 a
  month) while the gate held. A blocked promotion is a signal for QA to look at the closures, and
  the report says which typology the candidate stopped catching.
- **The tolerance is a choice.** With zero tolerance the gate also blocked healthy retrains in the
  backlog run, over 1 to 5 of 549-910 confirmed cases. 1% let those through and still blocked the
  shortcut by a wide margin. A real deployment would set it from a stated miss-rate budget.
- **The regression set only holds what was confirmed.** A pattern investigators have always waved
  through never enters it.

## Bounded state (v0.8)

The API kept every transaction it ever ingested, so memory grew for as long as it ran. The rules
look back at most 7 days and the features 30 days before an alert's first transaction, so a live
`History` only needs the last 37 days (`RETAIN`). v0.8 drops anything older.

Dropping is not quite free. Source of funds (v0.5) asks whether the customer has *ever* paid the
account the money came from, and a home buyer may have been saving into that brokerage for months.
So payments that age out are folded into a per-(customer, counterparty) count, and the evidence of
every alert that has fired is pinned so its evidence table and draft still resolve.

A year of synthetic transactions per seed, streamed through the monitor and the shipped model, with
every alert's features and decision compared to a run that keeps everything (`python -m amlwatch.retention`):

| 6 seeds x 365 days, 1,476 alerts | Transactions held at the end | Features differ | Decisions differ | Real cases lost |
| --- | --- | --- | --- | --- |
| Keep everything | 930,522 | - | - | - |
| Drop after 37 days | 106,926 | 19 | 2 | 0 |
| Drop after 37 days + payment counts | 106,926 | **0** | **0** | 0 |

- **A plain time-to-live breaks one feature, quietly.** All 19 changed alerts were legitimate home
  purchases whose savings payments had aged out. Every one scored higher, closer to a launderer, and
  2 crossed the threshold into the queue. No error, no failed test, just more false alerts.
- **With the counts, the bounded run decides all 1,476 alerts exactly as the full one.** A test
  replays a 150-day stream both ways and fails on any difference.

Memory, seed 7 (tracemalloc, transactions included):

| Days streamed | Keep everything | Bounded | Customer-counterparty relationships |
| --- | --- | --- | --- |
| 60 | 10.2 MB | 8.2 MB | 21,226 |
| 365 | 55.0 MB | 22.6 MB | 99,933 |
| 730 | 99.4 MB | 29.5 MB | 153,271 |

- **Bounded transactions are not bounded memory.** Raw transactions stay around 16,000-20,000 however
  long it runs. What still grows is one entry per customer-counterparty pair (the payment count, which
  also serves as the first-payment index that `reach` already kept), so memory now grows with new
  relationships, not with time. Most of those pairs are card merchants, which no feature asks about;
  keying the count only by counterparties that can send a pass-through-sized wire would cut it further.
- **Queries outside the window fail loudly.** Asking a bounded `History` about time it has dropped
  raises instead of returning a short answer, so a future feature with a longer lookback can't
  silently read a truncated history.
- **The offline evaluation still keeps everything.** It queries each alert as of its own time over a
  whole dataset, which needs the full history.

## Restarts (v0.9)

v0.8 made the live state small. It was still all in memory, so a restart lost it, and it is more
than 37 days of transactions: the monitor also remembers which senders each account has had before
(fan-in only counts new ones), when it last raised each typology on each account (the cooldown), and
how many alerts it has raised (alert ids are numbered from that). History has the payment counts.

v0.9 saves all of it (`snapshot.save`: gzipped JSON, written to a temp file and renamed, so a crash
mid-write leaves the previous snapshot). The API restores it on startup and saves on shutdown when
`AMLWATCH_STATE_PATH` is set, with triage decisions and investigator dispositions included.

Six synthetic years, each stopped on day 180 and brought back three ways, every later alert compared
with a run that never stopped (`python -m amlwatch.restart`):

| Restart on day 180, 6 seeds, 756 alerts after it | Missed | Extra | Decisions differ | Real cases lost | Old alerts raised again | Alert ids reused |
| --- | --- | --- | --- | --- | --- | --- |
| Cold: empty state | 68 | 80 (24 queued) | 12 | 1 | 0 | 477 |
| Replay the last 37 days first | 20 | 22 | 2 | 0 | 112 | 376 |
| Restore the snapshot | **0** | **0** | **0** | 0 | 0 | **0** |

- **A cold restart is wrong in ways that look normal.** Every regular sender of a small business is
  new again: 79 fan-in alerts appear that the uninterrupted run never raised, and 66 it did raise are
  gone or land on a different day. The
  structuring and pass-through models see no history and queue 12 alerts they would have suppressed,
  6 of them home purchases. One real structuring case is lost: its deposits fell on both sides of the
  restart.
- **Replay is the obvious fix and gets most of the way.** Rewinding the stream 37 days rebuilds every
  window, so structuring and pass-through come back right. It can't rebuild what is older than the
  window: senders last seen more than 37 days ago count as new again (20 fan-in alerts move), and two
  home buyers lose their savings history and are queued, the v0.8 failure again. It also raises 112
  alerts a second time for activity that had already alerted before the stop.
- **Both empty restarts reuse alert ids.** Ids count from the monitor's alert list, so after an empty
  restart `A00001` names a new alert while the old `A00001` is still in a case file.
- **The snapshot run matches exactly.** A test stops a 150-day stream, restores through JSON, and fails
  on any difference in alerts, decisions or ids. A year's state (seed 7: 17,201 transactions held, 208
  alerts) is a 2.1 MB file; saving takes 1.7 s and loading 0.2 s.

## The narrative contract

A draft is `ready` only if `validate()` passes every sentence:

1. it cites at least one transaction, as `[T0001234]`
2. every cited transaction belongs to the alert's evidence
3. every dollar amount equals a cited transaction's amount, the sum of the cited transactions, the sum
   of the cited inflows or outflows, or a named reference amount (only the $10,000 CTR threshold)
4. every `YYYY-MM-DD` date is the date of a cited transaction

The Claude drafter gets the evidence table and these rules. If its draft fails, it gets one retry with
the failing sentences as feedback. If the retry also fails, it's returned as `needs_review`, never
as `ready`.

The validator checks the evidence. It doesn't judge whether the activity is suspicious. A legitimate
home purchase that trips the pass-through rule still gets an accurate, fully cited draft. Deciding to
file is the investigator's job, and the draft exists to save them the typing, not the judgment.

## API

```bash
uvicorn amlwatch.api:app --port 8000   # seeds the synthetic dataset on startup
```

| Endpoint | |
| --- | --- |
| `POST /transactions` | Ingest a batch in timestamp order; returns any alerts it completes. Out-of-order → 422, duplicate id → 409 (ids are remembered for the 37-day window; anything older is out of order anyway) |
| `GET /queue?limit=` | The investigator queue: alerts triage kept, highest score first |
| `GET /alerts?typology=&status=queued\|suppressed` | All alerts, each with its triage decision |
| `GET /alerts/{id}` | Alert with its triage decision and evidence table |
| `GET /suppressed/sample?n=&seed=` | Reproducible random sample of suppressed alerts, for below-the-line review |
| `POST /alerts/{id}/narrative?drafter=template\|claude` | Draft and validate a SAR narrative |
| `POST /alerts/{id}/disposition` | Record an investigator's outcome (`escalated` or `closed`), tagged with its source: queue or below-the-line |
| `GET /dispositions?source=queue\|below_the_line` | Recorded outcomes |
| `GET /metrics` | Counts, the triage model version, and below-the-line results with an estimate of missed cases |
| `POST /admin/snapshot` | Save the live state now (needs `AMLWATCH_STATE_PATH`; it is also saved on shutdown) |

`drafter=claude` uses the official `anthropic` SDK with `ANTHROPIC_API_KEY`. The model defaults to
`claude-opus-5-5` (override with `AMLWATCH_MODEL`), and server-side refusal fallback is enabled.
Set `AMLWATCH_SEED_DEMO=0` to start with an empty monitor, `AMLWATCH_TRIAGE_MODEL` to load a
different model file, and `AMLWATCH_STATE_PATH` to restore the saved state on startup (instead of
seeding) and save it on shutdown.

## Tests

```bash
ruff check . && pytest
```

Rule edge cases (band and window boundaries, card spend, cooldown, out-of-order input), a regression
test for paycheck dilution of the pass-through ratio, adversarial drafts (no citation, foreign
citation, wrong amount, wrong date, right amount but wrong transaction), the Claude retry/review path
against a fake client, the API, and triage (features never read counterparty names, reach only counts
other customers and only the past, the threshold keeps every real training case, a held-out run,
live/offline feature parity, a planted look-ahead feature that parity must catch, decision replay,
and the shipped model matching its training recipe), and the retraining loop (queue-only retraining
never reviews what it hides; retraining with a below-the-line sample catches more), and source of funds
(only money the customer paid in counts, seasoning a source with transfers in doesn't, nothing after
the wire is read, and most generated buyers have a funding history while launderers never do), and a
recall check: the shipped model misses at most 1% of real cases on seeds it was never fitted or
calibrated on, and the promotion gate (an identical candidate is promoted, one that stops queueing a
typology is blocked, the tolerance admits a small slip, and in a cut-down shortcut run the gated model
keeps catching what the ungated one drops), and bounded state (old transactions age out while
payments to a counterparty are still counted, pinned evidence stays readable, asking about dropped
time raises, a home buyer who saved 90 days earlier gets the same features, and a 150-day stream
decides every alert the same as a full history), and restarts (a stream restored from a snapshot
matches one that never stopped, empty restarts reuse alert ids and replay raises old alerts again,
known senders and cooldowns survive a save, and the API restores decisions and dispositions).

## Roadmap

- Scheduled retraining job that runs the promotion gate, shadow-scores the candidate on live alerts,
  and routes blocked promotions to QA with the closures behind them.
- Counterparty registration data, to separate the last disguised cases from home buyers who moved money
  in from a bank this one has no history with.
- Key the payment counts only by counterparties that send large wires, so card merchants stop
  costing memory; snapshot incrementally (a write-ahead log of transactions since the last snapshot)
  instead of on shutdown only, so a crash loses nothing.
- Counterparty features beyond reach: registered-business flag, account age, linked accounts.
- Kafka consumer in front of `Monitor.ingest` and durable alert storage (Postgres).
- More typologies: round-dollar wires, dormant-account reactivation, rapid cross-border movement.
- Case view UI: alert, evidence table and draft side by side, with validator flags inline.

## License

MIT
