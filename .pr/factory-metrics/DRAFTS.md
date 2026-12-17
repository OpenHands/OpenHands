<p align="right"><b>DRAFT 1 → DRAFT 2 → DRAFT 3</b></p>

# Factory metric cards: how the drafts differ

This PR holds three drafts. None replaces another yet. Section 6 lists what is left to decide between DRAFT 1 and DRAFT 2.

- **DRAFT 1** (`.pr/factory-metrics/`): the design sheet, declaration pages and dashboard mockups.
- **DRAFT 2** (`.pr/factory-metric-cards/`): the card declaration and read shapes, checked against [automation#901](https://github.com/OpenHands/automation/pull/901), and a sample card UI.
- **DRAFT 3** (`.pr/factory-metrics-m1/`): the card types and card design for the first release (M1), from a review of every card on the revised experiment dashboard. See the DRAFT 3 section at the end.

The tables below compare DRAFT 1 and DRAFT 2.

| | DRAFT 1 | DRAFT 2 |
| --- | --- | --- |
| Folder | `.pr/factory-metrics/` | `.pr/factory-metric-cards/`, plus a sample UI in `src/` |
| Written | 25 Nov to 14 Dec 2026 | 16 Dec 2026 |
| Backend it was checked against | `main` on 25 Nov, open PRs [automation#811](https://github.com/OpenHands/automation/pull/811), [automation#812](https://github.com/OpenHands/automation/pull/812), [automation#817](https://github.com/OpenHands/automation/pull/817), [automation#818](https://github.com/OpenHands/automation/pull/818) | [automation#901](https://github.com/OpenHands/automation/pull/901) (outcome key contract 1), after [automation#873](https://github.com/OpenHands/automation/issues/873) / [automation#879](https://github.com/OpenHands/automation/pull/879) (stream names) and [automation#874](https://github.com/OpenHands/automation/issues/874) (card descriptors) |
| What it is | Design sheet (14 sheets, MC-01 to MC-09), plugin declaration pages, card sizes, two dashboard mockups | Card descriptor and read shapes, preflight rules, a sample factory manifest, working card components, a preview route |
| Every page is marked | grey **DRAFT 1** badge, top right | blue **DRAFT 2** badge, top right |

The sheet's visual design (anatomy, tokens, states, delta colours, value formatting) and the S, T and L sizes in
`card-sizes.html` are the same in both drafts. DRAFT 2 builds them; it does not redesign them.

## 1. Where things are declared

| Thing | DRAFT 1 | DRAFT 2 |
| --- | --- | --- |
| Outcome keys | `automation.outcomes.keys` on the automation plugin | Same place |
| Stream name | not present (it predates [automation#873](https://github.com/OpenHands/automation/issues/873)) | `automation.outcomes.stream_name` (merged in [automation#879](https://github.com/OpenHands/automation/pull/879)) |
| Key registry for a factory | registered one key at a time (`PUT /outcome-keys/{key}`) | built at install from the union of the members' `outcomes.keys`; a key declared with two meanings fails preflight |
| Cards | `automation.outcomes.suggested_cards[]` on the automation plugin. The sheet's examples use `PUT /factories/{id}/cards/{card}` (from the Notion "Metrics API" proposal) | `factory.metrics.cards[]` on the factory plugin, as [automation#874](https://github.com/OpenHands/automation/issues/874) asks |
| Metric display fields | on the key: `label`, `description`, `unit`, `direction`, `aggregation`, `target`; `kind: gauge` in the sheet | on the card: `title`, `description`, `display.{format, unit, precision, direction, chart}`; the key carries no display fields |

## 2. Key meaning

| | DRAFT 1 | DRAFT 2 |
| --- | --- | --- |
| Field | `semantics: increment \| total` ([automation#818](https://github.com/OpenHands/automation/pull/818)) and `grain` | `kind: flow \| level`, `reporting: events \| periods`, `grain` ([automation#901](https://github.com/OpenHands/automation/pull/901) replaced `semantics`) |
| `increment` | every fact counts | `kind: flow`, `reporting: events` |
| `total` | one number per period, latest wins | `reporting: periods`, with `kind: flow` (a daily total) or `kind: level` (a count right now) |
| Gauge (a reading such as open PRs) | `kind: gauge` on the metric (sheet) or `semantics: total` (pages) | `kind: level` with `reporting: events` or `periods` |
| Default aggregation | on the key (`aggregation`) | none: the card's `query.operation` says it. Allowed aggregations follow [automation#901](https://github.com/OpenHands/automation/pull/901)'s table |
| Table values | not covered | `type: json`, `shape: table.v1`, `columns[{name, title, type}]` |

## 3. Card descriptor

| Field | DRAFT 1 | DRAFT 2 |
| --- | --- | --- |
| Card id | `key` (pages) | `id` |
| Which key | `metric` (sheet), `source.metric` (pages) | `query.source.key`, optional `query.source.stream_name` |
| Card type | `display` string: `number`, `number_trend`, `sparkline`, `percent`, `progress`, `series`, plus `group_by` | `type`: `stat`, `time_series`, `table`, `event_table`. The chart style is `display.chart`: `sparkline`, `line`, `bar` |
| Query | flat on the card: `aggregation`, `window`, `compare`, `bucket`, `per`, `of`, `group_by`, `filter` | nested: `query.operation` (`aggregate`, `ratio`, `latest`, `list`), `query.window`, `query.compare`, `query.result` (`scalar`, `time_series` + `bucket`, `table`, `rows`) |
| Windows | `1d 7d 28d 30d 90d all` | `24h 7d 30d 90d ytd all`; a card with no window follows the dashboard |
| Compare | `previous_window`, `average` | `previous_window` |
| Rate (per day or week) | `aggregation: rate`, `per`, `of` | not in DRAFT 2 ([automation#874](https://github.com/OpenHands/automation/issues/874) reserves `rate`) |
| Share (MC-04 percent) | `display: percent` on a boolean key | `operation: ratio` with `numerator: count_true`, `denominator: count` |
| Target and progress (MC-05) | `target` on the metric | not in DRAFT 2 |
| Breakdown, variants, duration split (MC-06 to MC-08) | `group_by` a dimension (a gap in both) | `breakdown` held back until dimensions can be grouped |
| Table of rows | not covered | `table` card reading the latest `table.v1` value |
| Link | `link.url` | `link.url` |
| Size and order | S, T, L in `card-sizes.html` | `dashboard_hint.{order, size: small \| tall \| large}`, the same three sizes |

## 4. What a card read returns

| | DRAFT 1 | DRAFT 2 |
| --- | --- | --- |
| Fields | `value`, `previous`, `delta`, `delta_pct`, `status`, `n`, `as_of`, `series.values`, `numerator`, `denominator` (Notion proposal) | `value`, `count`, `window{label, since, until}`, `previous{value, count, window}`, `points[{time, value, count}]`, table `columns` + `rows` + `total_rows`, `as_of`, or `error{code, message}` |
| Where the math runs | client math over two aggregate calls | the service: one `GET /factories/{id}/metrics/reads` for all cards. It sets windows, the previous window, ratios and empty buckets |
| Empty buckets | non-empty buckets only (what the aggregate route returns) | filled by the service: `null` for a level, `0` for a flow |
| Delta and status | client computes `delta`, `delta_pct`, `status` | client computes the delta from `value` and `previous`; no `status` yet (no target) |

## 5. Evidence

| | DRAFT 1 | DRAFT 2 |
| --- | --- | --- |
| Checked answers | the answers marked `checked` on the declaration pages, against PR [automation#818](https://github.com/OpenHands/automation/pull/818) | every number on the preview, from a live service at [automation#901](https://github.com/OpenHands/automation/pull/901) (`seed.py` → `reads.json` → `gen_fixture.py`) |
| Built UI | none ("Nothing here is built") | `src/components/features/factories/metrics/`, preview at `/factories/metric-cards-preview` (behind `VITE_FACTORY_METRIC_CARDS_PREVIEW=true`), tests in `__tests__/` |
| Findings against the service | sheet 12 (gaps as of 25 Nov) | `factory-metric-cards/README.md` section 5 (six findings against [automation#901](https://github.com/OpenHands/automation/pull/901)) |

## 6. To decide

1. **Where cards live.** One option is to keep both lists: the automation's `suggested_cards` would feed the card
   picker (PRD-227), and the factory's `metrics.cards` would be the cards a factory ships ([automation#874](https://github.com/OpenHands/automation/issues/874)).
2. **Flat query (DRAFT 1) or nested query (DRAFT 2).**
3. **Display fields on the key as defaults.** Should `label`, `unit` and `direction` on a key be defaults that a
   card's `display` overrides?
4. **What goes into the first version:** `rate`, `1d` and `28d` windows, `compare: average`, `target` and progress.
5. **Key meaning vocabulary.** DRAFT 1 uses `semantics`, which [automation#901](https://github.com/OpenHands/automation/pull/901) replaced. Should DRAFT 1 be updated to
   `kind` and `reporting`?

## 7. DRAFT 3: what M1 needs

DRAFT 3 is in [`../factory-metrics-m1/README.md`](../factory-metrics-m1/README.md) (written 16 Dec 2026), with two card sheets: [`metric-card.html`](../factory-metrics-m1/metric-card.html) and [`table-card.html`](../factory-metrics-m1/table-card.html). It reviews the 21 cards kept on `experiment-dashboard-revised.html` and decides which card types and options the first release needs. It changes no shape in DRAFT 1 or DRAFT 2. It picks between them, and adds what neither covers.

| Topic | DRAFT 3 |
| --- | --- |
| Card types | Two: a Metric card (DRAFT 1's MC-01 to MC-04 and MC-09) and a Table card on `table.v1` (MC-06, MC-08). Progress to target (MC-05) and variant comparison (MC-07) leave M1. |
| Declaration and view | The plugin declares what a card measures. The dashboard saves how it is shown: size, chart, window, bucket, headline mode, rate unit, compare. DRAFT 2 puts size, chart and window in the declaration. |
| Rate | In M1, with `per` of `hour`, `day` or `week`, using DRAFT 1's definition. DRAFT 2 left it out. |
| Windows | `24h`, `7d`, `30d`, `all`. No `90d`, `ytd` or months. |
| Buckets | `hour`, `day`, `week`, each with a state: `complete`, `partial` or `missing`. For a key reported by period, an empty bucket is `missing`, not `0` as in DRAFT 2. |
| Build order | Eight steps. Each step unblocks cards, improves cards that already shipped, or both. |
| Data sources | Notes for every kept card: where its data comes from, its shape, and who writes it. |

The open questions are marked **Open** on the DRAFT 3 card sheets, and in section 8 of the glossary.

