<p align="right"><b>ALL DRAFTS</b> · <a href="DRAFTS.md">how the drafts differ</a> · <a href="GLOSSARY-FIXES.md">what to fix where</a></p>

# Factory metrics glossary

_Drafted by an AI agent (OpenHands) on behalf of John-Mason Shackelford._

One name for each concept, used in every layer:

1. Plugin manifests and install (the key registry, card declarations)
2. Writes (`POST /v1/outcomes`)
3. Read routes and payloads (`/outcomes/aggregate`, card reads)
4. The saved dashboard
5. TypeScript types, React components, i18n keys and UI labels

## Rules

1. **Merged names win.** A name in automation `main` (1.42.0), or in [#899](https://github.com/OpenHands/automation/pull/899) and [#901](https://github.com/OpenHands/automation/pull/901) once they merge, stays. An open issue, a draft or the UI changes to match it.
2. **One word has one meaning.** A word in this glossary means only what its row says, in every layer.
3. **Two changes of form are allowed:**
   - API types keep the wire name. Props and variables use the camelCase of the same words (`as_of` → `asOf`). This is what `src/types/automation.ts` and `automation-insights.ts` do today.
   - UI copy can be shorter than the wire name. Each such case is listed in the "UI label" column.
4. **A new concept gets a row here before it gets a field.**

Status: **Merged** (automation `main`) · **PR** (#899 or #901) · **Proposed** · **Open** (see section 7).

DRAFT 3 is the design. DRAFT 1 and DRAFT 2 are archives. Where a row says "Proposed (DRAFT 2)", DRAFT 3 kept that DRAFT 2 idea, and the name in this row is the one to use.

## 1. Outcome keys and facts

| Term | Wire name and values | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| outcome key | `key`; registry `factory.outcome_keys`, `GET /outcome-keys` | A named measurement that a factory accepts | Merged | "metric" for a key (DRAFT 1) |
| value type | `type`: `number` `string` `boolean` `datetime` `json` | The type of a key's values | Merged | `value_type` outside storage |
| kind | `kind`: `flow` `level` | A flow is an amount that happened and adds up over time. A level is a reading of how much exists now. #901 allows `level` only on number keys. | PR #901 | `kind` for anything else |
| reporting | `reporting`: `events` `periods` | One fact for each event, or one number for each period | PR #901 | `semantics`, `increment`, `total` |
| grain | `grain`: `hour` `day` `week` `month` | The length of a period, for a key reported by period | Merged | |
| contract | `contract`: `0` `1` | The version of the key definition | PR #899, #901 | |
| shape | `shape: table.v1`, with `columns[{name, title, type, constraints}]` | A `json` key that holds a table | Merged | A column `name` as a header. The header is `title`. |
| stream name | `stream_name` | The logical stream of the automation that wrote a fact | Merged | |
| fact | `values[]` or `payload` on write; a row of `GET /outcomes/values` | One stored value of a key | Merged | |
| period | `period`, for example `2026-11-24` | The period a fact reports, for a key reported by period | Merged | |
| effective time | `effective_at` | When an event fact counts | Merged | |
| dedupe key | `dedupe_key` | Makes a repeated event fact count once | Merged | |
| dimensions | `dimensions` | String labels on a fact. They are part of what makes a series. | Merged | |
| fact source | `source`: `agent` `user` `platform` | Who wrote the fact | Merged | `source` for anything else |
| platform key | prefix `platform.` | A key that the platform computes. The prefix is reserved and none exists yet. | Merged (reserved) | `builtin` |

## 2. Reading outcomes

| Term | Wire name and values | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| operation | `operation`: `sum` `count` `avg` `min` `max` `last` `count_true` `count_false` | The aggregation applied to a key's facts | Merged; `last` PR #901 | An `{type: aggregate, aggregation}` wrapper |
| ratio | `operation: ratio`, `numerator`, `denominator` (each an operation) | One operation divided by another, on one key | Proposed (DRAFT 2) | `percent` |
| since, until | `since` (inclusive), `until` (exclusive) | The bounds of a read | Merged | |
| window | `window`: `24h` `7d` `30d` `all`; a read returns `window {label, since, until}` | A named time range that resolves to `since` and `until` | Proposed (DRAFT 3) | `90d`, `ytd`, `1d`, `28d` in M1 |
| group by | `group_by`: `none` `hour` `day` `week` | Splits a read into buckets | Merged, without `hour` | `bucket {type, unit}`, `bucket.unit` |
| bucket | `buckets[{bucket, value, count, state, reported, expected}]` | One time slice of a grouped read. `bucket` is its start time, in UTC. | Merged for `bucket` `value` `count`; Proposed for the rest | `points`, `time` |
| bucket state | `state`: `complete` `partial` `missing` | Whether a bucket's period has ended, and whether it has a report | Proposed (DRAFT 3) | |
| value | `value` | The number a read returns | Merged | |
| count | `count` | How many facts a read used. UI label: "n". | Merged | `n` on the wire |
| previous | `previous {value, count, window}` | The same read over the window before | Proposed (DRAFT 2) | |
| as of | `as_of` | When the data was last updated | Proposed (DRAFT 2) | |
| read error | `error {code, message}` | Why one card's read was refused. The other cards still load. | Proposed (DRAFT 2) | |

## 3. Card declaration

| Term | Wire name and values | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| card declaration | `factory.metrics.cards[]` in the factory plugin | What a card measures. The plugin author writes it. | Proposed (#874) | "descriptor". The merged F20 docs say "outcome declarations" for the plugin manifest. |
| card id | `id` | A slug, unique within the factory | Proposed (#874) | |
| card type | `type`: `metric` `table` | Which component draws the card | Proposed (DRAFT 3) | `stat`, `time_series`, `event_table`, `kind` |
| query | `query {key, stream_name?, operation}` | The key and operation a card reads. The names match the aggregate route's parameters. | Proposed | `query.source`, `query.result` |
| title | `title` | The card's default title | Proposed (#874) | `display.title` |
| description | `description` | Text about the card. Where it is shown is Open (section 7). | Proposed (#874) | |
| link | `link {url}` | Makes the whole card a link | Proposed (DRAFT 1, 2) | |
| format | `display.format`: `number` `currency` `percent` `duration` | How the value is formatted | Proposed (DRAFT 2) | |
| unit | `display.unit`, for example `PRs` | The noun after a number. Nothing else is called `unit`. | Proposed (DRAFT 2) | `unit` for a bucket or a rate |
| precision, currency | `display.precision`, `display.currency` | Number of decimal places, and the currency code (ISO 4217) | Proposed (DRAFT 2) | |
| direction | `display.direction`: `up_is_good` `down_is_good` `neutral` | Which change is good. It sets the colour of the change chip and the target badge. | Proposed (DRAFT 1, 2) | `up_good`, `down_good` |
| target | `target` | One target number. Who owns it is Open. | Proposed (DRAFT 3, step 8) | |
| suggested view | `suggested_view {…}`, with the same fields as a view | The plugin's defaults for how the card is shown | Proposed (DRAFT 3) | `dashboard_hint` |

## 4. Views and card reads

| Term | Wire name and values | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| view | `view {size, chart, window, group_by, headline, per, rate_of, compare, max_rows, title, target}` | How one placed card shows its data. It is saved on the dashboard. | Proposed (DRAFT 3) | |
| size | `size`: `small` `tall` `large` `wide`. Design shorthand: S T L W. | The card's shape on the grid | Proposed; the shape of `wide` is Open | Letters on the wire |
| chart | `chart`: `none` `sparkline` `bars` `share_bar` | What draws the buckets or the ratio | Proposed (DRAFT 3) | `line`, `bar` |
| headline mode | `headline`: `window_total` `rate` `last_full_bucket` `last` | Which number the headline shows | Proposed (DRAFT 3) | `latest` |
| rate unit | `per`: `hour` `day` `week` | The time unit of a rate | Proposed (DRAFT 3) | `unit` for a rate |
| rate of | `rate_of`: `sum` `count` | Whether a rate divides the sum or the count | Proposed | |
| compare | `compare`: `none` `previous_window` | Adds `previous` to the read | Proposed (DRAFT 2, 3) | |
| max rows | `max_rows` | How many table rows are shown | Proposed (#877) | |
| card read | `GET`/`POST /factories/{id}/metrics/reads`, one entry per card: `{card_id, as_of, result}` or `{card_id, as_of, error}` | The values for each card on the page, computed with each card's view | Proposed (DRAFT 2, #875) | |

## 5. Card parts in the UI

From the anatomy sheet in [`../factory-metrics-m1/metric-card.html`](../factory-metrics-m1/metric-card.html). React subcomponents and props use these names.

| Part | Shows | Row |
| --- | --- | --- |
| title | `title`, or the view's title | Title row |
| link mark | › or ↗, when the card has a `link` | Title row |
| headline | `value`, after the headline mode | Headline row |
| unit and window label | `display.unit`, or the window label | Headline row |
| change chip | `value` minus `previous.value`, coloured by `direction` | Change row |
| compare label | `previous.window` and `previous.value` | Change row |
| chart | `buckets`, or a share bar for a ratio | Chart area |
| badge slot | The target badge, or a badge for a card state | Footer |
| footer text | "n = `count`", `as_of`, or a total | Footer |

Card states (No data, No prior data, Small sample, Stale, Error) are worked out on the client and have no wire field. Use one name for each, such as `isStale`. Do not use a single `state` or `status` prop for them, because `state` means bucket state.

## 6. Dashboard

| Term | Wire name | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| dashboard | Owned by [OHE-4444](https://linear.app/all-hands-ai/issue/OHE-4444) | The saved object for one factory: its placements and the page window | Proposed | "layout" for the saved object |
| placement | `cards[{card_id, view}]`, in order | One card on the dashboard and its view | Proposed | `PlacedCard {id}` |
| library | Declared cards that have no placement | Cards that can be added | Proposed (OHE-4444) | |
| card picker | UI only | The panel in edit mode that shows the library | Proposed (DRAFT 3, PRD-227) | |
| dashboard window | `window` on the dashboard | The window that cards follow when their view has no `window` | Proposed (DRAFT 3) | |
| card origin | `origin`: `platform` `factory` | Whether the platform or the factory plugin supplies the card | Proposed | `source`, `builtin`, `automation` |

## 7. Open decisions

1. **Saved object or layout.** This glossary uses "dashboard" for the saved object and "layout" only for the arrangement of cards on the grid. Then "Edit layout" stays as a label, and `useFactoryLayout` becomes `useFactoryDashboard`. Do we agree?
2. **The shape of `wide`.** DRAFT 3 (build step 4) says 4 columns × 3 rows. Vasco's branch uses 4 × 2. Pick one shape, or make two sizes.
3. **Reading the newest table.** `last` adds up the latest fact of each series, so it does not work for a `table.v1` key. #877 and DRAFT 2 call the table read `latest`. Either allow `last` on a table key when it has one series, or name a second operation on purpose. Do not keep `last` and `latest` as near-synonyms.
4. **Where `description` is shown:** as a hint line under the headline, or as a tooltip on the title.
5. **Who owns `target`:** the plugin, the user (the view), or both.
6. **The word "metric".** It is the name of the feature (`factory.metrics`, `/metrics/reads`, PRD-214) and of a card type (Metric card). It must not also mean an outcome key. Is the overlap between the feature and the card type acceptable?
7. **`buckets` or `points`.** This glossary keeps the merged `buckets[{bucket}]`. Renaming the route to `points[{time}]` is also possible, but then it must be done on purpose and everywhere.
8. **Archived DRAFT 2 code in this PR.** Keep the DRAFT 2 components and preview route behind their flag as a record, or remove them before #20068 merges. Either way, they are not moved onto the overview branch.

## 8. Retired names

| Old | New | Where it appears |
| --- | --- | --- |
| `semantics: increment` / `total` | `reporting: events` / `periods` | #874, the DRAFT 1 pages |
| `stat`, `time_series`, `table`, `event_table` (card types) | `type: metric` or `table`. A series is a view with a `chart`. | #874 to #877, DRAFT 2 (archived) |
| `query.source {type, key, stream_name}` | `query.key`, `query.stream_name` | #874 to #877, DRAFT 2 (archived) |
| `operation {type: aggregate, aggregation}` | `operation: sum` and so on | #874 to #877, DRAFT 2 (archived) |
| `query.result`, `result.bucket {type, unit}` | `view.group_by` | #875, #876, DRAFT 2 (archived) |
| `points[{time, …}]` | `buckets[{bucket, …}]` | #876, DRAFT 3 sheets, DRAFT 2 (archived) |
| `dashboard_hint {order, size}` | `suggested_view` | #874, DRAFT 2 (archived) |
| `display.chart: line` / `bar` | `view.chart: sparkline` / `bars` / `share_bar` / `none` | #876, DRAFT 2 (archived) |
| `display.max_rows` | `view.max_rows` | #877 |
| `up_good` | `up_is_good` | #874 |
| `90d`, `ytd`; `month` as a bucket | Not in M1 | #874, #876, DRAFT 2 (archived) |
| `display.title` | `title` | DRAFT 3 anatomy sheet |
| descriptor | declaration | #874 to #877, DRAFT 2 (archived) |
| `FactoryCard.kind` | `type` | Vasco's branch |
| `FactoryCard.source: builtin` / `automation` | `origin: platform` / `factory` | Vasco's branch |
| `PlacedCard {id, size}` | placement `{card_id, view}` | Vasco's branch |
