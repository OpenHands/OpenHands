<p align="right"><b>ALL DRAFTS</b> · <a href="GLOSSARY.md">glossary</a> · <a href="DRAFTS.md">how the drafts differ</a></p>

# What to fix where, to match the glossary

_Drafted by an AI agent (OpenHands) on behalf of John-Mason Shackelford, from a comparison of automation `main` (1.42.0), [#899](https://github.com/OpenHands/automation/pull/899), [#901](https://github.com/OpenHands/automation/pull/901), issues [#874](https://github.com/OpenHands/automation/issues/874) to [#877](https://github.com/OpenHands/automation/issues/877), the three drafts in this PR, and the `vasco/factory-overview-preview` branch._

Items are in the order they should be done. DRAFT 2 is an archive: nothing in it is renamed (section 4). An item that depends on an open decision names it, for example (Open 3). The numbers refer to section 7 of [`GLOSSARY.md`](GLOSSARY.md).

## 1. Automation service: merged code and open PRs

| # | Where | Now | Change | Why |
| --- | --- | --- | --- | --- |
| 1.1 | `outcome_aggregation.py`, `OutcomeBucketSize`; the `group_by` parameter on `GET .../outcomes/aggregate` | `day` `week` `month` | Add `hour`. `month` can stay on the route, but cards do not offer it in M1. | `grain` already has `hour`, but `group_by` does not. DRAFT 3 build step 5 needs hourly buckets for the `24h` window (#28 to #30). |
| 1.2 | `OutcomeAggregateBucket` | `{bucket, value, count}` | No rename. Add `state`, `reported` and `expected` here or in the card read, but with these names. | The glossary keeps `buckets[{bucket}]` (Open 7). |
| 1.3 | [#901](https://github.com/OpenHands/automation/pull/901), `last` | `last` adds up the latest fact of each series | Write down in the docs that `last` is not the read for the newest `table.v1` value (Open 3). | Stops `last` and `latest` from being used as synonyms. |

Nothing else in `main`, #899 or #901 needs a rename. Their names are the base of the glossary.

## 2. Automation issues: not built yet, so a change costs nothing

### [#874](https://github.com/OpenHands/automation/issues/874) Card declarations

| # | Now | Change |
| --- | --- | --- |
| 2.1 | "Cards do not redefine outcome key type, semantics, or grain". The validation rule names "semantics". | Say `type`, `kind`, `reporting` and `grain`. Validate against `allowed_aggregations(value_type, kind, reporting)` from #901. |
| 2.2 | `type: stat` (and `time_series`, `table`, `event_table` in #876 and #877) | `type: metric` or `table`. A time series is a view with `chart` and `group_by`, not a card type. |
| 2.3 | `query.source {type: outcomes, key, stream_name}` | `query.key` and `query.stream_name`, the names of the aggregate route's parameters. `type: outcomes` can come back when a second source exists. |
| 2.4 | `query.operation {type: aggregate, aggregation: sum}` | `query.operation: sum`, as on the aggregate route. A ratio is `operation: ratio` with `numerator` and `denominator`. |
| 2.5 | `query.window` and `query.result` | Remove both. They move to the view (2.6). |
| 2.6 | `dashboard_hint {order, size}` | `suggested_view`, with every view field (`size`, `chart`, `window`, `group_by`, `headline`, `per`, `rate_of`, `compare`, `max_rows`). `order` stays as the default order. |
| 2.7 | `display.direction: up_good` | `up_is_good`, `down_is_good`, `neutral` |
| 2.8 | Windows `all` `24h` `7d` `30d` `90d` | `24h` `7d` `30d` `all` for M1 |
| 2.9 | "descriptor" in the title and body | "declaration" |
| 2.10 | Nothing says a card can carry a target | Add an optional `target` (Open 5). |

### [#875](https://github.com/OpenHands/automation/issues/875) Scalar reads

| # | Now | Change |
| --- | --- | --- |
| 2.11 | It reads one card by id. The window comes from the declaration. | The card read takes each card's view: `POST /factories/{id}/metrics/reads` with `[{card_id, view}]`, or `GET` with the saved dashboard. That lets edit mode preview a view before it is saved. |
| 2.12 | The response is `{card_id, result}` | `{card_id, as_of, result}` or `{card_id, as_of, error {code, message}}`. A refused card does not fail the batch. |
| 2.13 | "Execute all visible/default metric cards" | Keep it in scope (Vasco's comment of Dec 14). "Visible" means the cards that have a placement on the dashboard. |
| 2.14 | No `previous`, rate or ratio | Add `compare: previous_window` → `previous {value, count, window}`, `headline: rate` with `per` and `rate_of`, and `operation: ratio`. These are DRAFT 3 build steps 2, 3 and 6. |

### [#876](https://github.com/OpenHands/automation/issues/876) Time series reads

| # | Now | Change |
| --- | --- | --- |
| 2.15 | `result.bucket {type: time, unit: day}`, with room for `field`, `dimension` and `numeric` buckets later | `view.group_by: hour` `day` `week`. If non-time grouping is added later, it gets a row in the glossary first. |
| 2.16 | `points[{time, value, count}]` | `buckets[{bucket, value, count, state, reported, expected}]` (Open 7) |
| 2.17 | Empty buckets come back as `0` | `0` for a key reported by event. For a key reported by period, `value: null` with `state: missing` (DRAFT 3 section 5). |
| 2.18 | `display.chart: line` | `view.chart: sparkline`, `bars`, `share_bar` or `none` |
| 2.19 | `month` among the bucket units | Not in M1 |

### [#877](https://github.com/OpenHands/automation/issues/877) Table and rows reads

| # | Now | Change |
| --- | --- | --- |
| 2.20 | The example columns are `{name: "PR", type}`, with no `title` | `{name: "pr", title: "PR", type}`. `name` is an identifier. The header is `title` (DRAFT 2 finding 4). |
| 2.21 | `operation: {type: latest}` | Settle the name of the newest-table read (Open 3). |
| 2.22 | `display.max_rows` | `view.max_rows` |
| 2.23 | `event_table`, `operation: list`, `result: rows` | Not in M1. Mark it as later. Its name will need a glossary row. |
| 2.24 | No headline | A Table card headline from a second key (DRAFT 3, build step 4): `query.headline_key`, or another name agreed first. |

### Tickets that do not exist yet

| # | What |
| --- | --- |
| 2.25 | Declaring keys on the automation plugin (`automation.outcomes.keys`). The model is `extra="forbid"` today, and no ticket covers it. |
| 2.26 | The dashboard object ([OHE-4444](https://linear.app/all-hands-ai/issue/OHE-4444)): `{window, cards[{card_id, view}]}`. The library is the declared cards that have no placement. |
| 2.27 | `platform.*` keys for run counts, so the platform cards on the Overview can use the same read path as factory cards |

## 3. Linear tickets

| # | Ticket | Change |
| --- | --- | --- |
| 3.1 | [OHE-4442](https://linear.app/all-hands-ai/issue/OHE-4442), [OHE-4443](https://linear.app/all-hands-ai/issue/OHE-4443) | Say "card declaration" instead of "card descriptor". Say "suggested view" instead of "hints". |
| 3.2 | [OHE-4444](https://linear.app/all-hands-ai/issue/OHE-4444) | It already says dashboard, library and "card order hints". Change "hints" to "suggested view", and add `view` to what a placement saves. |

## 4. This PR (#20068): the drafts

### DRAFT 3 (`.pr/factory-metrics-m1/`), now being finalized

| # | Where | Now | Change |
| --- | --- | --- | --- |
| 4.1 | `src/build_metric.py` (anatomy, bucket states), `src/plan.py` ("Hourly points") | `result.points[]` with `time` | `result.buckets[]` with `bucket` (Open 7) |
| 4.2 | `src/build_metric.py` and `src/build_table.py`, the anatomy rows | `display.title` | `title` |
| 4.3 | `README.md` section 3, `src/build_metric.py` options sheet | Headline mode `latest` | `last` |
| 4.4 | `README.md` section 3, the "Plugin declares / Dashboard saves" table | Unnamed | Add the wire names: `suggested_view` on the left, `view` on the right |
| 4.5 | `README.md` section 2.1 (step 4), `src/plan.py` | `W` is 4 columns × 3 rows | Settle `wide` (Open 2) |
| 4.6 | `README.md` | Card types "Metric card" and "Table card" | Keep these labels. Add the wire values `type: metric` and `table`. |

### DRAFT 2 (`.pr/factory-metric-cards/` and its code in `src/`): archive

DRAFT 3 replaces DRAFT 2. Nothing in DRAFT 2 gets renamed. It stays as a record, like DRAFT 1.

| # | Where | Change |
| --- | --- | --- |
| 4.7 | `.pr/factory-metric-cards/README.md`, `DRAFTS.md` | Mark DRAFT 2 as replaced by DRAFT 3. Say that its names are not the names to build with, and point to the glossary. |
| 4.8 | `src/types/factory-metrics.ts`, `src/components/features/factories/metrics/`, `src/utils/factory-metrics/`, `src/fixtures/factory-metric-cards/`, the preview route, `src/tailwind.css` (`metric-card-*`), and their tests | Do not move them onto the overview branch. Leave them in this PR, behind `VITE_FACTORY_METRIC_CARDS_PREVIEW`, or remove them before the PR merges (Open 8). |
| 4.9 | Same code | Before archiving it, keep what DRAFT 3 still uses: the value formats (`format-metric-value.ts`, DRAFT 3 section 7, item 6), the check of a declaration against its key (`validate-descriptor.ts`, item 7), the merge of member keys (`merge-outcome-keys.ts`) and the six findings against #901 (`README.md` section 5). Copy the logic into new files with glossary names. Do not rename the old files. |
| 4.10 | DRAFT 3 `README.md`, where it points to DRAFT 2 for a design | `/metrics/reads`, `ratio`, `previous` and the read spec are each called "DRAFT 2's". Name the glossary row instead, so DRAFT 3 does not need an archived draft to make sense. |

### DRAFT 1 (`.pr/factory-metrics/`)

| # | Where | Change |
| --- | --- | --- |
| 4.11 | Declaration pages and the design sheet | Leave them as they are, because they are a record. Point them to the glossary from `DRAFTS.md`. DRAFTS.md section 6, question 5 already asks whether to update `semantics`. |

## 5. Overview branch (`jpshackelford/factory-overview-cards`, from Vasco's preview)

| # | Where | Now | Change |
| --- | --- | --- | --- |
| 5.1 | `factory-cards.ts`, `FactoryCard.kind` | `number` `runs-per-day` `list` | `type: metric` or `table`. Runs per day is a Metric card with `chart: bars`. "Items by type" is a Table card. |
| 5.2 | `factory-cards.ts`, `FactoryCard.source` | `builtin` `automation` | `origin: platform` or `factory`. Card ids `builtin:*` become `platform:*`, and `sample:*` stays for the sample cards. |
| 5.3 | `factory-cards.ts`, `PlacedCard {id, size}` | Only id and size | Placement `{card_id, view}`, where `view` holds `size` now and the other view fields later |
| 5.4 | `factory-cards.ts`, `FactoryCard.sizes` | Allowed sizes, the default first | Keep the list of allowed sizes. Its first entry becomes `suggested_view.size`. |
| 5.5 | `use-factory-layout.ts`, `useFactoryLayout`, `FactoryLayout`, the localStorage key | "layout" | `useFactoryDashboard`, `FactoryDashboard` (Open 1). Rename the storage key at the same time, because there are no saved layouts to keep. |
| 5.6 | `tailwind.css`, `--grid-auto-rows-factory-card`; the size classes in `factory-card-frame.tsx` | `wide` is 4 columns × 2 rows | Settle the shape of `wide` (Open 2). This is the only card grid. DRAFT 2's `metric-card-*` grid is not carried over (4.8). |
| 5.7 | `factory-card-picker.tsx`, i18n `FACTORIES$CARDS_BUILT_IN`, `FACTORIES$CARDS_FROM_AUTOMATIONS` | "Built-in", "From automations" | Group the cards by `origin`. Rename the keys to `FACTORIES$CARDS_ORIGIN_PLATFORM` and `FACTORIES$CARDS_ORIGIN_FACTORY`. The labels can stay as they are. |
| 5.8 | `factory-card-picker.tsx`, i18n `FACTORIES$ADD_CARDS` | The panel is called "Add cards" | Keep the label. Name the component and the code after the card picker and the library. |
| 5.9 | `factory-run-overview.tsx`, `factory-runs-per-day.tsx` | Each draws its own number or bars | Draw them with the new Metric card, built from the DRAFT 3 sheets and the glossary, not from DRAFT 2's components. Their data still comes from the runs API until `platform.*` keys exist (2.27). |

## 6. UI labels that can stay

Rule 3 of the glossary lets these labels stay shorter than the wire name:

- "n = 70" for `count`
- "Edit layout" and "Reset to default" (Open 1)
- "Add cards" for the card picker
- "Small", "Tall", "Large", "Wide" for `size`
- S, T, L, W in the design sheets only
