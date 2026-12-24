<p align="right"><b>DRAFT 3</b> · <a href="../factory-metrics/DRAFTS.md">how the drafts differ</a></p>

# Factory metric cards: M1 scope and cross-cutting decisions (DRAFT 3)

_Drafted by an AI agent (OpenHands) on behalf of John-Mason Shackelford, from a review of the revised experiment dashboard._

DRAFT 3 narrows DRAFT 1 and DRAFT 2 to the first release (M1). It does not replace them: it decides which of their card types and options M1 needs.

This page holds only what the other documents do not. The card types, build order, card anatomy and options, bucket and card states, and what comes after M1 are on the two card sheets. How each card's data gets in is on the ingestion sheet. Names are in the glossary, and the changes needed to match them are in the fixes list.

Each statement has a status: **Decided** (agreed in the review), **Proposed** (suggested, not yet agreed) or **Open** (needs a decision).

## Documents

Handy docs from [OpenHands#20068 (design PR)](https://github.com/OpenHands/OpenHands/pull/20068):

- [How a factory metric gets from a plugin to a card](https://htmlpreview.github.io/?https://github.com/OpenHands/OpenHands/blob/8297f89/.pr/factory-metrics/flow.html)
- [Glossary](../factory-metrics/GLOSSARY.md), so terms and attributes are used consistently across all of the layers
- [Fixes](../factory-metrics/GLOSSARY-FIXES.md) we could make to keep things clean and consistent
- Prioritized list of [Metric Card](https://htmlpreview.github.io/?https://github.com/OpenHands/OpenHands/blob/ad62f7f/.pr/factory-metrics-m1/metric-card.html) and [Table Card](https://htmlpreview.github.io/?https://github.com/OpenHands/OpenHands/blob/ad62f7f/.pr/factory-metrics-m1/table-card.html) designs
- [Sample Dashboard](https://htmlpreview.github.io/?https://github.com/OpenHands/OpenHands/blob/ad62f7f/.pr/factory-metrics/experiment-dashboard-revised.html) drawing, built with real data from intel experiments. Card numbers on every sheet are its badge numbers. This page holds the supplementary requirements.
- Notes on [Data Ingestion for each Card](https://htmlpreview.github.io/?https://github.com/OpenHands/OpenHands/blob/docs/factory-metrics-design-discussion/.pr/factory-metrics-m1/ingest.html)

Rebuild the card sheets with `python3 .pr/factory-metrics-m1/src/build.py`, and the ingestion sheet with `python3 .pr/factory-metrics-m1/src/build_ingest.py`.

Other input: DRAFT 1 ([`../factory-metrics/`](../factory-metrics/)), DRAFT 2 ([`../factory-metric-cards/`](../factory-metric-cards/)), the automation service on `main`, and [automation#901](https://github.com/OpenHands/automation/pull/901) at `4042299`.

## 1. Cards in M1

**Decided.** 21 cards stay. The sheets draw all of them. This is where they came from:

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

## 2. Time rules

**Decided.** No weekly keys in M1: a key reported by period uses the `hour` or `day` grain.

**Proposed.** DRAFT 1's `1d` and `28d` windows are not carried over. `28d` only helps weekly keys, and M1 has none.

The next release (M2) ships before any factory has 60 days of data. So daily bars over `all` stay under the 365-bucket cap, and weekly keys never meet the `30d` window.

**Proposed rules** that extend the rate rules on the Metric card sheet (step 2):

1. A key reported by period is read in whole periods that have ended. For a daily key, `24h` becomes the last full day.
2. A rate unit longer than the window projects the rate (for example, per week over 24h). The hint line names the window.
3. A rate unit finer than the key's grain is allowed. The hint line names the grain.
4. When periods are missing, the hint line says how many were reported.

**Decided.** The change against the previous window counts the open bucket by the same rule as the headline.

## 3. How values are written

Pattern numbers are used on the ingestion sheet.

| Pattern | What the writer does | Safe with many writers |
| --- | --- | --- |
| 1. New event | Writes one fact per item, with a `dedupe_key` | Yes |
| 2. Complete value | Computes the whole value from the system of record (GitHub, the OpenHands API, Laminar), then writes it as a period total or a table snapshot | Yes. The last write is correct. |
| 3. Kept state | Keeps working state in the KV store, then writes the result as an outcome key | Only with one writer, or with `incr`, `patch` or `if_version` |

**Decided:** workers only write new events or complete values. Only the orchestrator keeps state between writes, as one writer. Of the cards, only #23 uses pattern 3.

**Decided:** the sample dark factory has a guard that stops two runs of one automation from overlapping. This guard should later move into the automation service. The service limits concurrent runs only per organisation and per service, so it does not stop overlapping runs.

**Proposed:** cards read outcome keys only, not the KV store. A KV value has no history, so a card that read it could not have a window, a comparison or a chart.

**Found:**

- **Worker conversations get no outcome token.** The service puts `AUTOMATION_OUTCOME_TOKEN` and `AUTOMATION_KV_TOKEN` only into the run's sandbox. A worker that the orchestrator starts gets neither, unless the orchestrator passes its token on. If it does, the worker's facts are recorded as the orchestrator's run, and the token expires after 24 hours.
- **Laminar can carry tags.** In the SDK, a conversation's `tags` become `conversation.tags.<key>` attributes on the root span. A spawner that sets `factory_id`, `worker` and `pr` puts them into Laminar. **Not yet checked:** that Laminar can add up child spans by tag for a time range, and that the Cloud app server's API can filter conversations by tag. The agent server's search cannot.

## 4. Requirements that apply to every card type, ranked

| Rank | Requirement | Cards |
| --- | --- | --- |
| 1 | Separate what the plugin declares from what the layout saves (glossary sections 3 to 5) | All |
| 2 | One read for every card on a page. It resolves windows, the previous window, buckets, bucket states and rates (glossary section 4, card read). It does not exist yet. | All |
| 3 | A way for worker conversations to write outcomes: give each worker a token, or have the orchestrator write for it | #8, #9, #12 to #15, #25, #27, #32 |
| 4 | A tag convention: every conversation carries `factory_id`, `worker` and `pr`, so that Laminar and the OpenHands API can attribute tokens, cost and duration | #13, #14, #16 to #18, #21, #22, #28 to #30 |
| 5 | Data quality states: `missing` apart from zero, stale data (`as_of` older than the grain implies), small `n`, `partial` buckets, reported-of-expected counts | Every card with a chart or an `n` |
| 6 | Value formats: compact token counts (39.1M, 2.80B), durations (1.6h, 16.0m), currency, percentage points | All |
| 7 | Check view options against the key when the layout saves them: rate only on a flow key, a bucket no finer than the grain, a share bar only on a percent card, whole periods for a key reported by period | All |
| 8 | A single-writer guard in the automation service | #23 |

## 5. Not in M1

- Weekly keys, and grouping by dimension (`breakdown` on any key). Breakdown cards use `table.v1` instead.
- Progress to target card (MC-05) and variant comparison card (MC-07).
- A flag column and a muted row on a Table card. A headline from a column, or a headline template.
- The month bucket, `90d`, `ytd`, compare against an era, ratio of two keys and a median in the service. The Metric card sheet 06 shows what M1 ships in their place.

## 6. Open questions that no sheet shows

1. Can the card picker (PRD-227) build a card from any declared key, or only from declared cards?
2. Can Laminar add up spans by conversation tag over a time range? Can the Cloud app server's API filter conversations by tag? (Section 3)

The other open questions are marked **Open** on the sheets (the median, who owns a target, small samples; the share bar's name and scale, section 8), and in glossary section 8.

## 7. Problems in the sample page

These need a fix before the page is used for renderings:

- The page footer says "the four new cards", but there are five (#28 to #32). #32 comes from the snapshot, not the call datasets.
- Footer text is cut off on #20 and #22. #11 and #24 had the same problem but are dropped.
- #16 has no share bars, and #17's rows are not sorted largest first, though MC-06 asks for both.
- #8's change row squeezes its sparkline. #28 to #30 move the change to the footer instead. One layout is needed for an S card with a sparkline.
- #18 shows "/ —" where p90 would go, because there is no p90 yet.

The card sheets already correct #8's rate (26.1 / day, not 70) and #31's comparison (against the previous day, not a chosen day).

## 8. Changes from building M1

These came from building the sample cards ([#21035](https://github.com/OpenHands/OpenHands/pull/21035), [#21036](https://github.com/OpenHands/OpenHands/pull/21036), [#21037](https://github.com/OpenHands/OpenHands/pull/21037)) and the service ([automation#976](https://github.com/OpenHands/automation/pull/976) and the pull requests that follow it). The sheets and the glossary are updated to match.

**Decided.** The Table card has no flag column and no muted row. Nothing needs a flag. A muted row needs a value in the written table, and the service has no way to write one.

**Decided.** Compact rows are not a declaration and not a saved option. Row height follows the card size, in the Canvas only. A Table card has no `compact` setting, and the Breakdown type is not needed.

**Decided.** The table bar is set in the declaration only: `bar {column, scale}`. The dashboard can show a bar, but cannot change what 100% means.

**Decided.** No headline templates in M1. A Table card headline is a second key and the declaration's `unit`. #18 reads its largest stage from `slowest_stage_minutes`, and its headline text no longer names the stage.

**Proposed.** The table bar scale is named and has no default: `max`, `total` or `fixed`. Sheet 02 of the Table card sheet shows each. `max` is what #18 draws today.

**Proposed.** The share bar is a value of `chart` on the Metric card. It fills value × 100%. The scale is named, and M1 allows one: fixed 0 to 1.

- It applies to `percent` cards only, with no `group_by`.
- A ratio under it must be `count_true` over `count`, so it cannot pass 1. A value over 1 fills the bar, and the text shows the real number.
- The result of a ratio carries `numerator` and `denominator`, for the "x of y" line. A fraction the automation writes has no counts and no such line.
- A written percent is stored as a fraction: 0.958, not 95.8. #21 and #22 on the ingestion sheet now write fractions.
- `display.denominator_unit` names the noun after the counts. It is not `count_unit`.

**Open.** The wire name of the share bar: the glossary says `share_bar` and the Canvas samples use `share`.

**Open.** Where the share bar's scale lives: the declaration or the view.

**Open.** #32's headline says "12 running now · 2 repos · 6 worker types". With no template, only the number and the `unit` can come from the declaration, so the rest has no source.

The screenshots in `screenshots/` still show the earlier cards: #16 with a "watch" badge and a muted row, and #18 with "implementation" in its headline. They need a new capture.
