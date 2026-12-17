<p align="right"><b>DRAFT 3</b> · <a href="../factory-metrics/DRAFTS.md">how the drafts differ</a></p>

# Factory metric cards: M1 card types and card design (DRAFT 3)

_Drafted by an AI agent (OpenHands) on behalf of John-Mason Shackelford, from a review of the revised experiment dashboard._

This page records the choices for the first release (M1). It covers two of the five open questions:

1. Which card types ship in M1.
2. The UI design of each card type.

It also records what the review found about questions 3 to 5: dashboard options, plugin declarations, and the read API. Those are not decided yet.

This is DRAFT 3. It narrows DRAFT 1 and DRAFT 2 to the first release. It does not replace them: it decides which of their card types and options M1 needs. [`../factory-metrics/DRAFTS.md`](../factory-metrics/DRAFTS.md) lists how the three drafts relate.

Two card sheets draw what this page decides, in the style of the revised experiment dashboard:

- [`metric-card.html`](metric-card.html): the Metric card. Anatomy, the build order, dashboard options, bucket states, card states, what comes after M1, and all 16 Metric cards.
- [`table-card.html`](table-card.html): the Table card. Anatomy, the build order, one table shown three ways, options and states, and all 5 Table cards.

Rebuild them with `python3 .pr/factory-metrics-m1/src/build.py`.

Each statement has a status:

- **Decided**: agreed in the review.
- **Proposed**: suggested, not yet agreed.
- **Open**: needs a decision.

Input:

- The revised experiment dashboard ([`../factory-metrics/experiment-dashboard-revised.html`](../factory-metrics/experiment-dashboard-revised.html)). Card numbers here are its badge numbers.
- DRAFT 1 ([`../factory-metrics/`](../factory-metrics/)) and DRAFT 2 ([`../factory-metric-cards/`](../factory-metric-cards/)).
- The automation service on `main`, and [automation#901](https://github.com/OpenHands/automation/pull/901) at `4042299`.

## 1. Cards in M1

**Decided.** 21 cards stay.

| Group | Cards |
| --- | --- |
| Keep | #27, #8, #9, #13, #23, #16, #17, #18 |
| New | #32, #28, #29, #30, #31 |
| From "For discussion" and "Not yet decided", most valuable first | #19, #15, #25, #14, #12 |
| Also kept | #20, #22, #21 |

**Decided.** These cards are dropped:

| # | Card | Effect |
| --- | --- | --- |
| 11 | Real-work share of merged PRs | It was the only card that counted PRs merged by people and Dependabot. |
| 4 | Conversations this era | #17's headline shows the same number. |
| 10 | Review coverage | No other card needs its data. |
| 24 | KV-cache budget in use | It was the only Progress to target card (MC-05). That type leaves M1. |

The revised page had already removed #1 to #3, #5, #6, #7 and #26. #26 was the only variant comparison card (MC-07).

## 2. Card types

**Proposed.** M1 has two card types. They share one layout: title, headline, change row, chart area, footer. They are separate types because they read different data.

| Type | Reads | Cards | Replaces (DRAFT 1) |
| --- | --- | --- | --- |
| Metric card | Aggregates of a `number` or `boolean` key | #27, #8, #9, #13, #23, #28, #29, #30, #31, #19, #15, #25, #14, #12, #21, #22 | MC-01 to MC-04, MC-09 |
| Table card | The latest `table.v1` value ([automation#834](https://github.com/OpenHands/automation/pull/834)) | #16, #17, #18, #20, #32 | MC-06, MC-08 |

**Open.** Should the share bar (#12, #15, #21, #22, #25) be a Metric card option or a separate Percent type? Should the compact rows of #16 to #18 be a Table card option or a separate Breakdown type? This page treats them as options.

### 2.1 Build order

**Proposed.** M1 is built in eight steps. A step is new code. It can unblock cards, improve cards that already shipped, or both:

- A card is unblocked at the first step where its headline and chart work.
- A later step can improve a card that already shipped, for example with a change chip or a target badge.
- A card is complete at the last step that changes it.
- Steps are ordered by the value of the cards they unblock. One step covers both card types.
- The order is about code only. Data ingestion (writers, tags, attribution, section 6) is a separate track, and it does not move a card.
- Colour comes with the target. It is not a reason to move a step.

| Step | Adds | Unblocks | Improves | Work |
| --- | --- | --- | --- | --- |
| 1. Card basics and time chart | Headline aggregate over the window, format and unit, link, card states, `n` and `as_of` footer. Buckets (`day`, `week`), sparkline in S, bars in T and L, "last full bucket" headline, bucket states (section 5). Sizes S, T and L. | #27, #31, #9, #13, #19, #14, #23 | | UI, read API |
| 2. Rate headline | Rate headline with `per`, rate of the count (section 4.1) | #8 | | Read API |
| 3. Compare | Previous window, change chip coloured by `direction`, percent changes in percentage points | | Change chip on #31, #9, #13, #19 | Read API (in DRAFT 2's spec) |
| 4. Tables: rows, headline, full width | Latest `table.v1` value, column titles, numeric columns right-aligned, cell text and links, "x of y rows", `as_of`. A headline from a second key, or from a column (sum, max, or the row with the max). The W size, 4 columns x 3 rows. | #32, #17, #20 | | UI, a `latest` read (DRAFT 2 finding 3), declaration, grid |
| 5. Hour bucket | The `hour` bucket, the default for `24h` | #28, #29, #30 | | Small service change: the service buckets by day, week and month today |
| 6. Share bar | Boolean ratio, share bar, "x of y" line. Neutral fill until step 8. | #15, #25, #12, #21, #22 | | UI (`ratio` is in DRAFT 2) |
| 7. Compact rows | Bar on one numeric column, flag column from an enum, muted row | #16, #18 | | UI |
| 8. Target | One target number and a direction, drawn as a badge. A share bar takes the badge's tone. | | Target badge on #8, #9, #13. Badge and bar colour on #15, #25, #12, #21, #22. | Declaration, UI |

Cards that later steps improve ship earlier without the improvement. For example, #31 ships at step 1 without its change chip. Cards unblocked after step 3, such as #28 to #30, ship with their change chip.

| Complete at | Cards |
| --- | --- |
| Step 1 | #27, #14, #23 |
| Step 3 | #31, #19 |
| Step 4 | #32, #17, #20 |
| Step 5 | #28, #29, #30 |
| Step 7 | #16, #18 |
| Step 8 | #9, #13, #8, #15, #25, #12, #21, #22 |

The card sheets draw each step with every card it unblocks or improves, as the card looks after that step.

**Found:** a Table card's headline cannot be computed from its rows in general. #17's rows add up to 233, but its headline is 251. #16's headline is a median, and medians do not add up. So step 4 needs a separate headline value.

**Open:** the median. Four Metric cards show a median: #9, #13, #14 and #23. The service has `sum`, `count`, `avg`, `min`, `max`, `count_true` and `count_false`, but no median. Step 1 treats these cards as a median that the automation computes for each period and writes as a key, and the card shows the latest value. The other choices are to show a mean, or to build a median in the service. A service median would be a new step, and these four cards would move to it.

### 2.2 After M1

| Work | Adds | Cards it would change |
| --- | --- | --- |
| Median in the service | p50, later p90 | #9, #13, #23, and #14 as drawn, unless it is built in M1 (section 2.1) |
| Ratio of two keys | `sum(a) / sum(b)` over the window | #21, #22 |
| Fixed-range compare | Compare against an era, a named range or a chosen day | #9, #13, #19, #21, #22, #28 to #31 as drawn |
| Extra footer stats | Min, max, peak and total computed by the service, bucket footnotes | #19, #23 as drawn |

Until then, these cards ship with the compromises in section 6.

## 3. Dashboard options and plugin declarations

The review found four groups of cards where the cards in a group read the same data and differ only in how they show it:

| Cards | Same data | Differences |
| --- | --- | --- |
| #30, #31 | Tokens | #30: S, sparkline, 24h, hour buckets, rate per hour.<br>#31: T, bars, all days, day buckets, last full day. |
| #8, #27 | Merged PRs | #8: S, sparkline, rate per day.<br>#27: L, bars, whole run, last full day. |
| #28, #29, #30 | Three keys | The same options on each card. |
| #16, #17, #18 | Could be one `table.v1` with columns for worker, conversations, median tokens and median duration | The columns shown, which column has a bar, the headline. |

**Proposed.** The plugin declares what a card measures. The dashboard saves how the card shows it. DRAFT 2 puts size, chart and window in the factory declaration.

| Plugin declares (what) | Dashboard saves (how) |
| --- | --- |
| Key and stream | Size: S, T, L, W |
| Operation: `sum count avg min max last`, `ratio`, later `median` | Chart. Metric card: none, sparkline, bars, share bar. Table card: columns, bar column, rows shown. |
| Format, unit, precision, direction | Window: follow the dashboard, or pinned |
| Default title, description, link | Bucket: from the window, or `hour`, `day`, `week` |
| Default target | Headline: window total, rate, last full bucket, latest |
| Headline key (Table card) | Rate unit (`per`) and rate of sum or count |
| Suggested view: defaults for every option on the right | Compare: none, or previous window |
| | Title override, target override, position |

The operation stays in the declaration, because it defines what the number means. The headline mode is a view option. #30's rate per hour and #31's daily total both come from `sum`.

**Open:**

- Does a target belong to the plugin, or to the user?
- Can the card picker (PRD-227) build a card from any declared key, or only from declared cards?
- The dashboard must check the saved options against the key when it saves them, not only at install (section 7, item 7).

## 4. Time rules

| Rule | M1 | Status |
| --- | --- | --- |
| Grain of a key reported by period | `hour`, `day`. No weekly keys in M1. | Decided |
| Windows | `24h`, `7d`, `30d`, `all`, or follow the dashboard | Decided |
| Removed windows | `90d`, `ytd` | Decided |
| DRAFT 1 windows not carried over | `1d`, `28d`. `28d` only helps weekly keys, and M1 has none. | Proposed |
| Buckets | `hour`, `day`, `week` | Decided |
| Default bucket | `24h`: hour. `7d`, `30d`, `all`: day | Proposed |
| Rate unit (`per`) | `hour`, `day`, `week` | Decided |
| Months | Not in M1, as a bucket or a rate unit | Decided |

The next release (M2) ships before any factory has 60 days of data. So daily bars over `all` stay under the 365-bucket cap, and weekly keys never meet the `30d` window.

### 4.1 Rate

A rate is the window's total, divided by the window's length in the rate unit. That is DRAFT 1's definition (`declarations/count.html`, examples A to H). It does not depend on how often the plugin reports, or on the grain of the key.

**Proposed rules:**

1. A rate applies only to a flow key.
2. A rate can be of the sum (the default) or of the count.
3. No rate over `all`, because `all` has no fixed length.
4. A key reported by period is read in whole periods that have ended. For a daily key, `24h` becomes the last full day.
5. A rate unit longer than the window projects the rate (for example, per week over 24h). The hint line names the window.
6. A rate unit finer than the key's grain is allowed. The hint line names the grain.
7. A missing period counts as zero in a rate (DRAFT 1 example H), and the hint line says how many periods were reported.
8. With a rate headline, each chart point is shown in the rate unit: the bucket total divided by the bucket length.

## 5. Bucket states

**Decided.** A bucket that is not complete looks different on the chart. For a key reported by period, an empty bucket is missing, not zero. `partial` and `missing` are separate states.

| `state` | Meaning | `value` | Drawn as | Status |
| --- | --- | --- | --- | --- |
| `complete` | The bucket's period has ended | The number | Solid | Decided |
| `partial` | The bucket's period has not ended yet | The number so far | Hatch fill and a 1 px outline. Tooltip: "in progress, as of 13:10". The sparkline's last segment is dashed. | Decided (style proposed) |
| `missing` | A key reported by period has no report for the bucket | `null` | Dotted outline at the baseline, no fill | Decided (style proposed) |

DRAFT 2 filled an empty bucket of a flow key with `0`. That now applies only to keys reported for each event, where no events means zero.

**Proposed:** windows snap to bucket boundaries, so no bucket is cut by the edge of the window. `partial` then means only "not ended yet".

**Proposed:** when a bucket is coarser than the key's grain, the point says how many periods were reported:

```jsonc
{ "time": "2026-10-24T00:00:00Z", "value": 1.21e9, "state": "complete", "reported": 15, "expected": 24 }
{ "time": "2026-10-26T00:00:00Z", "value": 2.00e9, "state": "partial",  "reported": 13, "expected": 24 }
{ "time": "2026-10-27T00:00:00Z", "value": null,   "state": "missing" }
```

**Decided:** a bucket with missed reports keeps its normal fill. It gets no colour. The tooltip says "15 of 24 hours reported".

**Proposed:** a small dim dot (`text-dim`) on the axis under such a bar, as a hint to hover.

### 5.1 Which buckets the headline counts

**Decided.**

| Headline mode | Open bucket |
| --- | --- |
| Last full bucket | Not counted |
| Rate | Not counted |
| Window total | Counted, as "so far" |
| Change against the previous window | The same rule as the headline |

### 5.2 Colour

**Proposed rule:** colour shows status and direction: target badges and change chips. Data that you can trust less is shown with quiet styling and a tooltip, never colour. Missing data does not change what a card measures. It only changes how sure you can be of the number.

**Open:** apply the rule to small samples too. DRAFT 1 turns the `n` text to `warning` when `n` is below the minimum, and drops the change chip. Under this rule, the `n` text would be muted with a tooltip, and the change chip would still be dropped.

## 6. Data sources

The notes below came from the review. Section 6.1 describes how values are written. [`ingest.html`](ingest.html) shows each card with its keys and sample writes, in build order.

| # | Card | Type, size | Sources | Data shape | Writer | M1 compromise |
| --- | --- | --- | --- | --- | --- | --- |
| 27 | Merged PRs per day, whole run | Metric, L, bars | a. The worker that merges the PR.<br>b. A GitHub metrics automation that runs through the day. | a. One event per merged PR, `dedupe_key` = PR.<br>b. Hourly count, a key reported per hour. | a. Worker, with a token from the orchestrator.<br>b. The metrics automation. | none |
| 8 | Throughput, merged PRs / day | Metric, S, sparkline, rate per day | Same as #27 | Same as #27 | Same as #27 | none |
| 9 | PR → merge, median | Metric, S, compare | Same as #27. The merge record carries the merge time. | Same as #27 | Same as #27 | Median (section 2.1) |
| 13 | Cost per merged PR, tokens | Metric, S, compare | a. Laminar, if conversations carry a PR tag.<br>b. An automation that reads agent traces. | One `pr_tokens` fact per PR, added up from the PR's conversations | The merge worker, or the automation | Median (section 2.1) |
| 14 | Cost per merged PR, USD | Metric, S | Conversation cost in Laminar or agent traces (`accumulated_cost`) | One `pr_cost_usd` fact per PR, in the same record as #13 | Same as #13 | Median (section 2.1). Self-hosted models have no price, so this sample factory shows $0. |
| 23 | Orchestrator tick cadence, median | Metric, S | a. Laminar, orchestrator conversations by tag.<br>b. The orchestrator reports start and end, or the duration.<br>c. A hook on orchestrator conversations. | The gap since the last tick, one event per tick. The last tick time is kept in KV. | The orchestrator (single writer) | Median (section 2.1). Average, min and max work today. |
| 16 | Spend by pipeline / worker type | Table, T, compact rows | a. Laminar.<br>b. An automation that reads the OpenHands API or traces. Conversations are tagged by worker. | One `table.v1` per period. The headline is a second key. | An automation | none |
| 17 | Conversations by worker type | Table, T | Same as #16 | Same as #16 | An automation | none |
| 18 | Worker duration by stage | Table, T, bar column | Same as #16. Duration is the last event's timestamp minus the first (`events/search`, `sort_order` `TIMESTAMP` or `TIMESTAMP_DESC`, `limit=1`), or the time spent `running`. Count finished conversations only. | Same as #16. The headline is the row with the max. | An automation, or each worker writes its own duration when it finishes | none |
| 32 | Active conversations | Table, W | The OpenHands API, listing running conversations by tag | One `table.v1` snapshot | The orchestrator at each step. Workers may also write, if each builds the full table from the API. | none |
| 28 | LLM calls per hour | Metric, S, sparkline, rate per hour | a. Laminar, if traces carry the factory ID.<br>b. An automation that reads trace events. | A key reported per hour, written more than once an hour | One automation for #28 to #30 | Compare against the previous window, not an era |
| 29 | Tool calls per hour | Same as #28 | Same as #28 | Same as #28 | Same as #28 | Same as #28 |
| 30 | Tokens per hour | Same as #28 | Same as #28 | Same as #28 | Same as #28 | Same as #28 |
| 31 | Tokens per day | Metric, T, bars, last full day | The key of #30 | The key of #30 | none | Compare against the previous window, not a chosen day |
| 19 | Host occupancy | Metric, S, compare | An automation computes it | A level key reported per period | An automation | Compare against the previous window, not an era |
| 15 | Rework rate | Metric, S, share bar | An automation computes it | Proposed: one boolean fact per PR (`pr_needed_fix_round`) | An automation | none |
| 25 | Testing-worker retry rate | Metric, S, share bar | An automation computes it | Proposed: one boolean fact per PR (`pr_testing_retried`) | An automation | none |
| 12 | Merge retry rate | Metric, S, share bar | An automation computes it | Proposed: one boolean fact per PR (`pr_merge_retried`) | An automation | none |
| 20 | Host CPU / I-O load | Table, T, headline | An automation computes it | One `table.v1` per period, plus a headline key | An automation | none |
| 22 | Tool-call error rate | Metric, S, share bar | Laminar, or an automation | Error and call counts per hour | An automation | Without a ratio of two keys: a percent per period, not the true ratio over the window |
| 21 | LLM cache hit rate | Metric, S, share bar | Laminar, or an automation | Cached and prompt token counts per hour | An automation | Same as #22 |

**Proposed:** the per-PR facts for #9, #12, #13, #14, #15, #25 and #27 can be one submission per merged PR, with `dedupe_key` set to the PR. Then `ratio` gives the boolean cards their percent, "x of y" line, window and comparison.

### 6.1 How values are written

| Pattern | What the writer does | Safe with many writers |
| --- | --- | --- |
| 1. New event | Writes one fact per item, with a `dedupe_key` | Yes |
| 2. Complete value | Computes the whole value from the system of record (GitHub, the OpenHands API, Laminar), then writes it as a period total or a table snapshot | Yes. The last write is correct. |
| 3. Kept state | Keeps working state in the KV store, then writes the result as an outcome key | Only with one writer, or with `incr`, `patch` or `if_version` |

**Decided:** workers only write new events or complete values. Only the orchestrator keeps state between writes, as one writer. Of the cards above, only #23 uses pattern 3.

**Decided:** the sample dark factory has a guard that stops two runs of one automation from overlapping. This guard should later move into the automation service.

**Proposed:** cards read outcome keys only, not the KV store. A KV value has no history, so a card that read it could not have a window, a comparison or a chart.

**Found:**

- **Worker conversations get no outcome token.** The service puts `AUTOMATION_OUTCOME_TOKEN` and `AUTOMATION_KV_TOKEN` only into the run's sandbox. A worker that the orchestrator starts gets neither, unless the orchestrator passes its token on. If it does, the worker's facts are recorded as the orchestrator's run, and the token expires after 24 hours.
- **The service does not stop overlapping runs.** It limits concurrent runs only per organisation and per service. That is why the sample factory needs its own guard.
- **Laminar can carry tags.** In the SDK, a conversation's `tags` become `conversation.tags.<key>` attributes on the root span. A spawner that sets `factory_id`, `worker` and `pr` puts them into Laminar. It is not yet checked that Laminar can add up child spans by tag for a time range.
- **The agent server's conversation search cannot filter by tag.** An automation must list conversations and filter them itself. The Cloud app server's API is not yet checked.
- **Reporting more than once an hour works.** For a key reported per period, the latest report for each automation, period and dimension set wins. Each run must also re-report the previous hour, so that a report made part-way through an hour does not stay as that hour's final value.

## 7. Requirements that apply to every card type, ranked

| Rank | Requirement | Cards |
| --- | --- | --- |
| 1 | Separate what the plugin declares from what the dashboard saves (section 3) | All |
| 2 | One read for every card on a page. It resolves windows, the previous window, buckets, bucket states and rates. This is DRAFT 2's `/metrics/reads`, which does not exist yet. | All |
| 3 | A way for worker conversations to write outcomes: give each worker a token, or have the orchestrator write for it | #8, #9, #12 to #15, #25, #27, #32 |
| 4 | A tag convention: every conversation carries `factory_id`, `worker` and `pr`, so that Laminar and the OpenHands API can attribute tokens, cost and duration | #13, #14, #16 to #18, #21, #22, #28 to #30 |
| 5 | Data quality states: `missing` apart from zero, stale data (`as_of` older than the grain implies), small `n`, `partial` buckets, reported-of-expected counts | Every card with a chart or an `n` |
| 6 | Value formats: compact token counts (39.1M, 2.80B), durations (1.6h, 16.0m), currency, percentage points | All |
| 7 | Check view options against the key when the dashboard saves them: rate only on a flow key, a bucket no finer than the grain, a share bar only on a ratio, whole periods for a key reported by period | All |
| 8 | A single-writer guard in the automation service | #23 |

## 8. Not in M1

- Month bucket and month rate unit. This includes fixed or calendar months, and rates over calendar months.
- Windows `90d` and `ytd`.
- Weekly keys.
- Progress to target card (MC-05). Variant comparison card (MC-07).
- Compare against an era, a named range, or a chosen day. These cards compare against the previous window in M1: #9, #13, #19, #21, #22, #28 to #31.
- Ratio of two keys, unless M1 needs #21 and #22 to show the true ratio.
- Grouping by dimension (`breakdown` on any key). Breakdown cards use `table.v1` instead.

## 9. Open questions

1. Is the share bar a Metric card option or a separate type? Are compact rows a Table card option or a separate type? (Section 2)
2. Median: build it in the service (a new step), write medians from the automation, or show a mean? (Section 2.1)
3. Does a target belong to the plugin or the user? Can the card picker use any declared key? (Section 3)
4. Do small samples use the quiet style instead of `warning`? (Section 5.2)
5. Can Laminar add up spans by conversation tag over a time range? Can the Cloud API filter conversations by tag? (Section 6.1)
6. How do workers get an outcome token? (Section 7, item 3)

## 10. Problems in the sample page

These need a fix before the page is used for renderings:

- #8 says "70 merged PRs / day" with n = 70, but the highest bar on #27 is 53. The 70 came from the removed goal-band card #1 ("Issues → merged PR, vs prev 31d"). From #27's last 7 days, the rate is 26.1 / day. The card sheet uses that.
- #31's "vs Oct 23" compares against a chosen day. Against the previous day (Oct 24, cut short by a 9-hour outage) the change is +131%, not +53.8%.
- The page footer says "the four new cards", but there are five (#28 to #32). #32 comes from the snapshot, not the call datasets.
- Footer text is cut off on #20 and #22. #11 and #24 had the same problem but are dropped.
- #16 has no share bars, and #17's rows are not sorted largest first, though MC-06 asks for both.
- #8's change row squeezes its sparkline. #28 to #30 move the change to the footer instead. One layout is needed for an S card with a sparkline.
- #18 shows "/ —" where p90 would go, because there is no p90 yet.
