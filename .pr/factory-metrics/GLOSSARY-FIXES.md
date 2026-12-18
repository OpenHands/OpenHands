<p align="right"><b>ALL DRAFTS</b> · <a href="GLOSSARY.md">glossary</a> · <a href="DRAFTS.md">how the drafts differ</a></p>

# What to fix where, to match the glossary

_Drafted by an AI agent (OpenHands) on behalf of John-Mason Shackelford, from a comparison of automation `main` (1.42.0), [#899](https://github.com/OpenHands/automation/pull/899), [#901](https://github.com/OpenHands/automation/pull/901), issues [#874](https://github.com/OpenHands/automation/issues/874) to [#877](https://github.com/OpenHands/automation/issues/877), the Linear tickets, the three drafts in this PR, and the `vasco/factory-overview-preview` branch._

The sections are in the order to do them. DRAFT 2 is an archive, so nothing in it is renamed (section 4). "Open n" refers to section 8 of [`GLOSSARY.md`](GLOSSARY.md).

## 1. The automation fix PR

One PR in OpenHands/automation, on top of [#901](https://github.com/OpenHands/automation/pull/901). It changes merged code, so it is a breaking change. Outcomes have no production use yet, so now is the time to make it.

**Title:** `feat!: return points with RFC 3339 times from outcome aggregates, and group by hour`

### What changes on the wire

`GET /factories/{id}/outcomes/aggregate?group_by=…`:

```jsonc
// before
{ "key": "merged_prs", "operation": "sum", "group_by": "day",
  "buckets": [ { "bucket": "2026-10-24", "value": 12, "count": 12 } ] }

// after
{ "key": "merged_prs", "operation": "sum", "group_by": "day",
  "points": [ { "time": "2026-10-24T00:00:00Z", "value": 12, "count": 12 } ] }
```

| # | Change | Why |
| --- | --- | --- |
| 1.1 | `buckets` becomes `points`, and each `bucket` becomes `time` | One slice is a bucket on the request side and a point on the response side (glossary section 2) |
| 1.2 | `time` is the start of the bucket as an RFC 3339 UTC instant, not a label (`2026-10-24` or `2026-10`) | One format for every `group_by`. A month label and an hour bucket cannot share a label format. The card read and the UI need no parser for each size. |
| 1.3 | `group_by` accepts `hour` | `grain` already has `hour`. DRAFT 3 step 5 needs hourly points for the `24h` window (#28 to #30). |
| 1.4 | No other change. `since`, `until`, `count`, `operation`, the order (oldest first) and missing buckets (left out) stay. | Filling missing buckets and marking their state is the card read's job (section 2), not this route's |

### Files

| File | Change |
| --- | --- |
| `openhands/automation/outcome_schemas.py` | `OutcomeAggregateBucket {bucket}` becomes `OutcomeAggregatePoint {time: UtcDatetime}`. `OutcomeAggregateResponse.buckets` becomes `points`. |
| `openhands/automation/outcome_aggregation.py` | `OutcomeBucketSize` becomes `OutcomeGroupBy` and gains `hour`. `BucketAggregate` becomes `PointAggregate`. `aggregate_buckets` becomes `aggregate_points`. `_bucket` returns the start instant for SQLite and PostgreSQL, with an `hour` case. `_latest_in_each_series` is unchanged. |
| `openhands/automation/outcome_router.py` | `group_by: Literal["none", "hour", "day", "week", "month"]`, and the response built with `points` |
| `tests/test_outcome_aggregation.py` | `reference_bucket` returns an instant and has an `hour` case. The `group_by` loop adds `hour`. The assertions read `points[].time`. |
| `tests/test_outcome_kind.py`, `test_outcome_replay.py`, `test_outcome_semantics.py`, `test_outcome_visibility.py` | Read `points` and `time` |
| `.agents/skills/verify-automation/references/feature-map/F20-outcomes.md` | "day, week and month buckets" becomes "hour, day, week and month buckets". Name `points[].time` in `F20.aggregate`. |

### Tests to add

- `group_by=hour` on a key reported for each event and on a key reported by `hour` period. It must give the same points on SQLite and PostgreSQL.
- An hour boundary: a fact at `10:59:59.9996Z` lands in the `10:00` point. This is the same rounding case that the SQLite comment covers for days.
- `time` for `week` is the Monday at `00:00:00Z`. `time` for `month` is the first day of the month at `00:00:00Z`.
- A `last` read of a level with `group_by=hour`: the latest fact of each series in each hour, added together.

### Release note

> **Breaking:** grouped outcome aggregates return `points: [{time, value, count}]` instead of `buckets: [{bucket, value, count}]`. `time` is the start of the bucket as an RFC 3339 UTC instant. `group_by` accepts `hour`.

### Not in this PR

No card read, no declarations and no pages. Those come with sections 2 and 3. The raw route stays a primitive for one key.

## 2. Automation issues: not built yet, so a change costs nothing

### [#874](https://github.com/OpenHands/automation/issues/874) Card declarations

| # | Now | Change |
| --- | --- | --- |
| 2.1 | "Cards do not redefine outcome key type, semantics, or grain". The validation rule names "semantics". | Say `type`, `kind`, `reporting` and `grain`. Validate against `allowed_aggregations(value_type, kind, reporting)` from #901. |
| 2.2 | `type: stat` (and `time_series`, `table`, `event_table` in #876 and #877) | `type: metric` or `table`. A time series is a view with `chart` and `group_by`, not a card type. |
| 2.3 | `query.source {type: outcomes, key, stream_name}` | `query.key` and `query.stream_name`, the names of the aggregate route's parameters |
| 2.4 | `query.operation {type: aggregate, aggregation: sum}` | `query.operation: sum`, as on the aggregate route. A ratio is `operation: ratio` with `numerator` and `denominator`. A Table card query has no `operation`. |
| 2.5 | `query.window` and `query.result` | Remove both. The window and `group_by` are view settings (2.6). |
| 2.6 | `dashboard_hint {order, size}` | `default_view`, with every view field (`size`, `chart`, `window`, `group_by`, `headline`, `per`, `rate_of`, `compare`, `max_rows`). The order of `cards[]` is the default order. A placed card saves only what the user changed (glossary section 5). |
| 2.7 | `display.direction: up_good` | `up_is_good`, `down_is_good`, `neutral` |
| 2.8 | Windows `all` `24h` `7d` `30d` `90d` | `24h` `7d` `30d` `all` for M1 |
| 2.9 | "descriptor" in the title and body | "declaration" |
| 2.10 | Nothing says a card can carry a target | Add an optional `target` (Open 4) |
| 2.11 | The sizes are `small` and others | `small` `tall` `large` `full` (decided). Say which sizes each card type allows (Open 2). |

### [#875](https://github.com/OpenHands/automation/issues/875) Scalar reads, which becomes the page read

| # | Now | Change |
| --- | --- | --- |
| 2.12 | It reads one card by id. The window comes from the declaration. | `POST /factories/{id}/pages/{page_id}/reads` with `{window?, cards?: [{card_id, view?}]}`. With no `cards`, read the page's layout. A `view` in the request is laid over the saved view, so edit mode can show values for a change that is not saved. |
| 2.13 | The response is `{card_id, result}` | `{card_id, as_of, result}` or `{card_id, as_of, error {code, message}}`. A refused card does not fail the batch. |
| 2.14 | "Execute all visible/default metric cards" | Keep it in scope (Vasco's comment of 14 Dec). With a `null` layout, read the declared cards in order. |
| 2.15 | No view resolution | Work out each card's view from `default_view`, the saved `view` and the request `view`. Drop a changed setting that is not valid for the key, and use the default (glossary section 5). |
| 2.16 | No `previous`, rate or ratio | `compare: previous_window` returns `previous {value, count, window}`. `headline: rate` uses `per` and `rate_of`. `operation: ratio`. These are DRAFT 3 build steps 2, 3 and 6. |

### [#876](https://github.com/OpenHands/automation/issues/876) Time series reads

| # | Now | Change |
| --- | --- | --- |
| 2.17 | `result.bucket {type: time, unit: day}`, with room for `field`, `dimension` and `numeric` buckets later | `view.group_by: hour` `day` `week`. If grouping by something other than time is added later, it gets a glossary row first. |
| 2.18 | `points[{time, value, count}]` | Keep this. It now matches the aggregate route after the Fix PR. Add `state`, `reported` and `expected`. |
| 2.19 | Empty buckets come back as `0` | `0` for a key reported for each event. For a key reported by period, `value: null` with `state: missing` (DRAFT 3 section 5). |
| 2.20 | `display.chart: line` | `view.chart: sparkline`, `bars`, `share_bar` or `none` |
| 2.21 | `month` among the bucket units | Not offered by cards in M1. The raw route keeps it. |

### [#877](https://github.com/OpenHands/automation/issues/877) Table and rows reads

| # | Now | Change |
| --- | --- | --- |
| 2.22 | The example columns are `{name: "PR", type}`, with no `title` | `{name: "pr", title: "PR", type}`. `name` is an identifier. The header is `title` (DRAFT 2 finding 4). |
| 2.23 | `operation: {type: latest}` | No `operation`. A Table card shows the newest fact of its key. |
| 2.24 | Nothing about several writers | Say what happens when two automations write the key (Open 7) |
| 2.25 | `display.max_rows` | `view.max_rows` |
| 2.26 | `event_table`, `operation: list`, `result: rows` | Not in M1. Mark it as later. Its name will need a glossary row. |
| 2.27 | No headline | `query.headline_key`: a second key that gives the headline (DRAFT 3, step 4) |

### Tickets that do not exist yet

| # | What |
| --- | --- |
| 2.28 | Declaring keys on the automation plugin (`automation.outcomes.keys`). The model is `extra="forbid"` today, and no ticket covers it. |
| 2.29 | `platform.*` keys for run counts, so the platform cards on the Overview can use the same read path as factory cards |

## 3. Linear tickets

| # | Ticket | Change |
| --- | --- | --- |
| 3.1 | [OHE-4444](https://linear.app/all-hands-ai/issue/OHE-4444) pages and layouts | **Before Vasco builds the layout API.** Store a placement as `{card_id, view?}`, not `{card_id, size}`. In M1 only `view.size` is set. Use `card_id`, not `cardId`. Use the route `GET` and `PUT /factories/{id}/pages/{page_id}`, with `cards: null` until someone saves a layout. Change "hints" to `default_view`. Add `full` to the sizes (decided). |
| 3.2 | [OHE-4472](https://linear.app/all-hands-ai/issue/OHE-4472) library | Return each declaration with its `type` and `default_view.size`. "Descriptor" becomes "declaration". |
| 3.3 | [OHE-4442](https://linear.app/all-hands-ai/issue/OHE-4442), [OHE-4443](https://linear.app/all-hands-ai/issue/OHE-4443) | "Card descriptor" becomes "card declaration". "Dashboard" becomes page and layout. Point to the page read (2.12) for the one request per page that Vasco and Rohit agreed on, polled every 5 to 10 seconds. |

## 4. This PR (#20068): the drafts

### DRAFT 3 (`.pr/factory-metrics-m1/`)

| # | Where | Now | Change |
| --- | --- | --- | --- |
| 4.1 | `src/build_metric.py` (anatomy) | `result.points[]` with `time` | Keep this. The automation route will match it after the Fix PR. |
| 4.2 | `src/build_metric.py` and `src/build_table.py`, the anatomy rows | `display.title` | `title` |
| 4.3 | `README.md` section 3, `src/build_metric.py` options sheet | Headline mode `latest` | `last` |
| 4.4 | `src/build_table.py`, `README.md` step 4 | The Table card read is `latest` (`/outcomes/values?limit=1`) | The newest fact. No operation. |
| 4.5 | `README.md` section 3, the "Plugin declares / Dashboard saves" table | No wire names. "Dashboard saves". | Add the wire names: `default_view` on the left, `view` on the right. "Dashboard saves" becomes "The layout saves". Say that a placed card saves only what the user changed. |
| 4.6 | `README.md` section 2.1 (step 4), `src/plan.py`, both sheets | The W size, 4 columns × 3 rows | `full`, F on the sheets (decided) |
| 4.7 | `README.md` | Card types "Metric card" and "Table card" | Keep these labels. Add the wire values `type: metric` and `table`. |
| 4.8 | `README.md`, where it points to DRAFT 2 for a design | `/metrics/reads`, `ratio`, `previous` and the read spec are called "DRAFT 2's" | Name the glossary row instead, so DRAFT 3 does not need an archived draft to make sense |

### DRAFT 2 (`.pr/factory-metric-cards/` and its code in `src/`): archive

DRAFT 3 replaces DRAFT 2. Nothing in DRAFT 2 is renamed. It stays as a record, like DRAFT 1.

| # | Where | Change |
| --- | --- | --- |
| 4.9 | `.pr/factory-metric-cards/README.md`, `DRAFTS.md` | Mark DRAFT 2 as replaced by DRAFT 3. Say that its names are not the names to build with, and point to the glossary. |
| 4.10 | `src/types/factory-metrics.ts`, `src/components/features/factories/metrics/`, `src/utils/factory-metrics/`, `src/fixtures/factory-metric-cards/`, the preview route, `src/tailwind.css` (`metric-card-*`), and their tests | Do not move them onto the overview branch. Leave them in this PR behind `VITE_FACTORY_METRIC_CARDS_PREVIEW`, or remove them before the PR merges (Open 6). |
| 4.11 | Same code | Keep what DRAFT 3 still uses: the value formats (`format-metric-value.ts`, DRAFT 3 section 7, item 6), the check of a declaration against its key (`validate-descriptor.ts`, item 7), the merge of member keys (`merge-outcome-keys.ts`), and the six findings against #901 (`README.md` section 5). Copy the logic into new files with glossary names. Do not rename the old files. |

### DRAFT 1 (`.pr/factory-metrics/`)

| # | Where | Change |
| --- | --- | --- |
| 4.12 | Declaration pages and the design sheet | Leave them as they are, as a record. Link the glossary from `DRAFTS.md`. |

## 5. Overview branch (`jpshackelford/factory-overview-cards`, from Vasco's preview)

| # | Where | Now | Change |
| --- | --- | --- | --- |
| 5.1 | `factory-cards.ts`, `FactoryCard.kind` | `number` `runs-per-day` `list` | `type: metric` or `table`. Runs per day is a Metric card with `chart: bars`. "Items by type" is a Table card. |
| 5.2 | `factory-cards.ts`, `FactoryCard.source` | `builtin` `automation` | `origin: platform` or `factory`. Card ids `builtin:*` become `platform:*`. `sample:*` stays for the sample cards. |
| 5.3 | `factory-cards.ts`, `PlacedCard {id, size}`, and `sanitizeLayout` | Each placement stores its size, and a bad size falls back to the first allowed size | Placement `{card_id, view?}`. Store only the settings the user changed. Work out the view as `{...defaultView, ...view}`, and drop a setting that is not allowed for the card (glossary section 5). |
| 5.4 | `factory-cards.ts`, `FactoryCard.sizes` | Allowed sizes, the default first | `defaultView.size` for the default. The allowed list depends on Open 2. |
| 5.5 | `use-factory-layout.ts`, `useFactoryLayout`, `FactoryLayout`, the localStorage key | One layout per factory | Keep "layout". Store it under the page id `default`, in the shape of the page (`{id, name, cards}`), so the move to the OHE-4444 API changes only where it is stored. Rename the storage key at the same time. No saved layouts need to be kept. |
| 5.6 | `tailwind.css`, `--grid-auto-rows-factory-card`; the size classes in `factory-card-frame.tsx` | `wide` is 4 columns × 2 rows | Add `full` (4 × 3). Remove `wide` until a design needs it (decided). |
| 5.7 | `factory-card-picker.tsx`, i18n `FACTORIES$CARDS_BUILT_IN`, `FACTORIES$CARDS_FROM_AUTOMATIONS` | "Built-in", "From automations" | Group the cards by `origin`. Rename the keys to `FACTORIES$CARDS_ORIGIN_PLATFORM` and `FACTORIES$CARDS_ORIGIN_FACTORY`. The labels can stay. |
| 5.8 | `factory-card-picker.tsx`, i18n `FACTORIES$ADD_CARDS` | The panel is called "Add cards" | Keep the label. Name the component and the code after the card picker and the library. |
| 5.9 | `factory-card-size-glyph.tsx`, i18n `FACTORIES$CARD_SIZE_WIDE` | "Wide" | `FACTORIES$CARD_SIZE_FULL`, "Full width" |
| 5.10 | `factory-run-overview.tsx`, `factory-runs-per-day.tsx` | Each draws its own number or bars | Draw them with the new Metric card, built from the DRAFT 3 sheets and the glossary, not from DRAFT 2's components. Their data still comes from the runs API until `platform.*` keys exist (2.29). |
| 5.11 | The edit UI | No view settings yet | When view settings come, mark each setting the user changed, and offer "Reset" for one setting and for the card (glossary section 5). |
