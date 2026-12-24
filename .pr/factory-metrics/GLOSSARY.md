<p align="right"><b>ALL DRAFTS</b> · <a href="DRAFTS.md">how the drafts differ</a> · <a href="GLOSSARY-FIXES.md">what to fix where</a></p>

# Factory metrics glossary

_Drafted by an AI agent (OpenHands) on behalf of John-Mason Shackelford._

One name for each concept, used in every layer:

1. Plugin manifests and install (the key registry, card declarations)
2. Writes (`POST /v1/outcomes`)
3. Read routes and payloads (`/outcomes/aggregate`, card reads)
4. The saved layout of each page
5. TypeScript types, React components, i18n keys and UI labels

## Rules

1. **Clarity wins.** Outcomes have no production use yet, so now is the time for a breaking change that makes a name clearer. Otherwise, a merged name stays, and open issues, drafts and the UI change to match it.
2. **One word has one meaning.** A word in this glossary means only what its row says, in every layer.
3. **Two changes of form are allowed:**
   - The wire is snake_case (`card_id`, `as_of`). TypeScript props and variables use the camelCase of the same words (`cardId`, `asOf`), as `src/types/automation.ts` does today.
   - UI copy can be shorter than the wire name. Section 7 lists these labels.
4. **A new concept gets a row here before it gets a field.**

Status: **Merged** (automation `main`) · **PR** (#899 or #901) · **Fix PR** (the automation change in [`GLOSSARY-FIXES.md`](GLOSSARY-FIXES.md) section 1) · **Decided** · **Proposed** · **Open** (section 8).

DRAFT 3 is the design. DRAFT 1 and DRAFT 2 are archives. Where a row names DRAFT 2, DRAFT 3 kept that idea, and the name in the row is the one to use.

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
| fact | `values[]` or `payload` on write; a row of `GET /outcomes/values` | One stored value of a key. Every fact is kept, including old tables and replaced period reports. | Merged | |
| series | No wire name | The facts of one key from one automation with one set of dimensions | Merged (#901 docs) | |
| period | `period`, for example `2026-11-24` | The period a fact reports, for a key reported by period | Merged | |
| effective time | `effective_at` | When an event fact counts | Merged | |
| dedupe key | `dedupe_key` | Makes a repeated event fact count once | Merged | |
| dimensions | `dimensions` | String labels on a fact. They are part of what makes a series. | Merged | |
| fact source | `source`: `agent` `user` `platform` | Who wrote the fact | Merged | `source` for anything else |
| platform key | prefix `platform.` | A key that the platform computes. The prefix is reserved and no such key exists yet. | Merged (reserved) | `builtin` |

## 2. Reading outcomes

| Term | Wire name and values | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| operation | `operation`: `sum` `count` `avg` `min` `max` `last` `count_true` `count_false` | The aggregation applied to a key's facts | Merged; `last` PR #901 | An `{type: aggregate, aggregation}` wrapper |
| last | `operation: last`, and the headline mode `last` | The latest fact of each series, added together | PR #901 | `latest` anywhere on the wire |
| ratio | `operation: ratio`, `numerator`, `denominator` (each an operation) | One operation divided by another, on one key | Proposed (DRAFT 2) | `percent` |
| newest fact | No wire name. A Table card query has no `operation`. | What a Table card shows: the newest fact of its `table.v1` key | Decided | `latest`, or `last` for a table |
| since, until | `since` (inclusive), `until` (exclusive) | The bounds of a read | Merged | |
| window | `window`: `24h` `7d` `30d` `all`; a read returns `window {label, since, until}` | A named time range that resolves to `since` and `until` | Proposed (DRAFT 3) | `90d`, `ytd`, `1d`, `28d` in M1 |
| group by | `group_by`: `none` `hour` `day` `week` `month`. Cards offer `hour` `day` `week` in M1. | Splits a read into buckets | Merged without `hour`; `hour` in the Fix PR | `bucket {type, unit}`, `bucket.unit` |
| bucket | No wire name | One time slice that `group_by` makes, such as one UTC day | Decided | |
| point | `points[{time, value, count}]`; a card read adds `state`, `reported`, `expected` | The result for one bucket. `time` is the start of the bucket, as an RFC 3339 UTC instant (`2026-10-24T00:00:00Z`). | Fix PR (today `buckets[{bucket}]` with a date label) | `buckets` in a response |
| bucket state | `points[].state`: `complete` `partial` `missing` | Whether a bucket's period has ended, and whether it has a report | Proposed (DRAFT 3) | |
| value | `value` | The number a read returns | Merged | |
| count | `count` | How many facts a read used. UI label: "n". | Merged | `n` on the wire |
| previous | `previous {value, count, window}` | The same read over the window before | Proposed (DRAFT 2) | |
| as of | `as_of` | When the data was last updated | Proposed (DRAFT 2) | |
| read error | `error {code, message}` | Why one card's read was refused | Decided | |

A bucket and a point are two sides of one slice. `group_by` asks for buckets, and the read returns one point for each bucket. This is the only pair of words for one thing, and it is on purpose.

## 3. Card declaration

| Term | Wire name and values | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| card declaration | `factory.metrics.cards[]` in the factory plugin | What a card measures. The plugin author writes it. | Proposed (#874) | "descriptor". The merged F20 docs say "outcome declarations" for the plugin manifest. |
| card id | `id` in a declaration; `card_id` everywhere else | A slug, unique within the factory | Decided | `cardId` on the wire |
| card type | `type`: `metric` `table` | Which component draws the card | Decided | `stat`, `time_series`, `event_table`, `kind` |
| query | Metric card: `query {key, stream_name?, operation}`. Table card: `query {key, stream_name?}`. | The key a card reads, and for a Metric card the operation. The names match the aggregate route's parameters. | Decided | `query.source`, `query.result` |
| headline key | `query.headline_key` (Table card) | A second key that gives a Table card its headline (DRAFT 3, step 4). The headline is one number and `display.unit`: it has no template and is not computed from a column. | Decided | |
| table bar | `bar {column, scale, min?, max?}` (Table card declaration) | A bar on one numeric column. `scale`: `max` (100% is the largest value), `total` (100% is the sum) or `fixed` (100% is `max`, from `min`). There is no default scale. The dashboard cannot change it. | Bar in the declaration only: Decided. The three scales: Proposed. | `row_style`, `barColumn` |
| denominator unit | `display.denominator_unit` | The noun after the counts of a ratio: "3 of 20 merged PRs". Not `count_unit`, which is the noun in the footer. | Proposed | |
| title | `title` | The card's default title | Proposed (#874) | `display.title` |
| description | `description` | Text about the card. Where it is shown is Open (section 8). | Proposed (#874) | |
| link | `link {url}` | Makes the whole card a link | Proposed (DRAFT 1, 2) | |
| format | `display.format`: `number` `currency` `percent` `duration` | How the value is formatted | Proposed (DRAFT 2) | |
| unit | `display.unit`, for example `PRs` | The noun after a number. Nothing else is called `unit`. | Proposed (DRAFT 2) | `unit` for a bucket or a rate |
| precision, currency | `display.precision`, `display.currency` | Number of decimal places, and the currency code (ISO 4217) | Proposed (DRAFT 2) | |
| direction | `display.direction`: `up_is_good` `down_is_good` `neutral` | Which change is good. It sets the colour of the change chip and the target badge. | Proposed (DRAFT 1, 2) | `up_good`, `down_good` |
| target | `target` | One target number. Who owns it is Open. | Proposed (DRAFT 3, step 8) | |
| default view | `default_view {…}`, with the same fields as a view | The plugin's value for each view setting that a placed card has not changed (section 5) | Decided | `dashboard_hint`, `suggested_view`, `initial_view` |

What a card measures (`query`, `display`) cannot be changed on a placed card. How it is shown (its view) can.

## 4. Views and card reads

| Term | Wire name and values | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| view | `view {size, chart, window, group_by, headline, per, rate_of, compare, max_rows, title, target}` | How one placed card shows its data | Proposed (DRAFT 3) | |
| size | `size`: `small` `tall` `large` `full`. Design sheets: S, T, L, F. | The card's shape. On the 4-column grid: 1×1, 1×2, 2×2, 4×3. `wide` is kept for a later full-width size two rows high. | Decided (OHE-4444 for `small` `tall` `large`; OHE-4483 and automation#930 for `full`) | Spans or letters on the wire |
| chart | `chart`: `none` `sparkline` `bars` `share_bar` | What draws the points or the ratio. A share bar fills value × 100%, so its scale is fixed 0 to 1. It is for a `percent` card, with no `group_by`. The wire name is Open: the Canvas samples use `share`. | Proposed (DRAFT 3) | `line`, `bar` |
| headline mode | `headline`: `window_total` `rate` `last_full_bucket` `last` | Which number the headline shows | Proposed (DRAFT 3) | `latest` |
| rate unit | `per`: `hour` `day` `week` | The time unit of a rate | Proposed (DRAFT 3) | `unit` for a rate |
| rate of | `rate_of`: `sum` `count` | Whether a rate divides the sum or the count | Proposed | |
| compare | `compare`: `none` `previous_window` | Adds `previous` to the read | Proposed (DRAFT 2, 3) | |
| max rows | `max_rows` | How many table rows are shown | Proposed (#877) | |
| card read | `POST /factories/{id}/pages/{page_id}/reads` with `{window?, cards?: [{card_id, placement_id?, view?}]}`. The answer has one entry per placement: `{placement_id, card_id, as_of, result}` or `{placement_id, card_id, as_of, error}`. | The values for a page's placements. With no `cards`, it reads the page's layout. A `view` in the request is laid over the saved one, so edit mode can show real values for a change that is not saved. One refused placement does not fail the others. | Decided; `placement_id` automation#946, released in 2.2.0 | `GET` with no views; one request per card; an answer keyed only by `card_id` |
| placement id (in a read) | `placement_id` in each entry of `cards`, and in each answer entry | The placement that a read is for. Section 7 defines it. A request entry with no `placement_id` reads the placement known by its `card_id`, and its answer has `placement_id` equal to `card_id`. A `placement_id` can be in a request only once. The read stream sends one update per placement. | Decided (automation#946, released in 2.2.0) | `placementId` on the wire |

## 5. How a card's view is worked out

**Decided.** A placed card saves only the view settings that someone changed. Every other setting comes from the card's `default_view`.

```jsonc
// declaration:  "default_view": { "size": "small", "chart": "sparkline", "headline": "rate", "per": "day" }
// placement:    { "card_id": "throughput", "placement_id": "throughput-2", "view": { "size": "large" } }
// card options: { "placement_id": "throughput-2", "card_id": "throughput", "options": { "headline": "window_total" } }  (Proposed, automation#954)
// shown as:     large, sparkline, window total
```

1. A card's view is its `default_view`, then the placement's saved view on top, then the `view` in a card read request on top. Each layer replaces only the settings it names. In 2.2.0 the saved view is the placement's `view` in the layout (automation#950). Proposed (automation#954): the saved view is the placement's card options, on top of any legacy `view` left in the layout.
2. A plugin update changes every setting that the user has not changed.
3. When the result is not valid for the key (for example `headline: rate` on a level key), the read drops each changed setting that makes it invalid and uses the default for it. If the result is still not valid, it uses `default_view`. It never fails the page.
4. "Reset" on a card removes its saved settings, and "Reset" on one setting removes that setting. A reset keeps the placement's `size`, because `size` is part of the layout. In 2.2.0 a reset changes the placement's `view`. Proposed (automation#954): "Reset" on a card deletes its card options (`DELETE .../card-options/{placement_id}`), and "Reset" on one setting sends that setting as `null` in a `PATCH`.
5. The edit UI marks each setting that the user changed. A value that follows the plugin is then not a surprise.

## 6. Card parts in the UI

From the anatomy sheet in [`../factory-metrics-m1/metric-card.html`](../factory-metrics-m1/metric-card.html). React subcomponents and props use these names.

| Part | Shows | Row |
| --- | --- | --- |
| title | `title`, or the view's title | Title row |
| link mark | › or ↗, when the card has a `link` | Title row |
| headline | `value`, after the headline mode | Headline row |
| unit and window label | `display.unit`, or the window label | Headline row |
| change chip | `value` minus `previous.value`, coloured by `direction` | Change row |
| compare label | `previous.window` and `previous.value` | Change row |
| chart | `points`, or a share bar for a ratio | Chart area |
| badge slot | The target badge, or a badge for a card state | Footer |
| footer text | "n = `count`", `as_of`, or a total | Footer |

Card states (No data, No prior data, Small sample, Stale, Error) are worked out on the client and have no wire field. Use one name for each, such as `isStale`. Do not use a single `state` or `status` prop for them, because `state` means bucket state.

## 7. Pages and layouts

From [OHE-4444](https://linear.app/all-hands-ai/issue/OHE-4444) (agreed on 16 Dec 2026), and decided here.

| Term | Wire name | Means | Status | Do not use |
| --- | --- | --- | --- | --- |
| page | `GET /factories/{id}/pages/{page_id}` → `{id, name, window?, cards}` | One named page of a factory's cards. The first page, `default` ("Default"), is made when it is first read. The UI shows one page in M1. | Decided (OHE-4444) | "dashboard" for the saved object |
| layout | `cards`: `null`, or `[{card_id, placement_id?, view?}]` in order | The placements on one page, their placement ids, their order and their `size`. Each page has one layout. `null` means nobody has arranged the page, so the cards and their order come from the declarations. `[]` means the page was emptied on purpose. In 2.2.0 the `view` can also hold other view settings, including `title` and `footer` (automation#952). | Decided (OHE-4444; `placement_id` automation#946, released in 2.2.0). The `view` holds only `size`: Proposed (automation#954). | "multiple layouts" (there is one per page) |
| placement | One entry of `cards` | One card on the page. The same card can have more than one placement. Its settings other than `size` are its card options. | Decided (automation#946, released in 2.2.0). Settings in card options: Proposed (automation#954). | `PlacedCard {id}`, `cardId`. A placement is identified by `placementId`, not `id`. |
| placement id | `placement_id` on a layout entry, optional. It has the shape of a card id, up to 73 characters. | Tells apart the placements of one card. It is unique on the page, and the client chooses it. Canvas uses `<card_id>`, `<card_id>-2`, `<card_id>-3`, and so on. A placement saved without one is known by its `card_id`, so pages saved before it still load. Canvas sends `placement_id` only when it differs from `card_id`. Card reads and card options are keyed by it. | Decided (automation#946, released in 2.2.0; Canvas #20944, draft) | `placementId` on the wire; `id` for a placement |
| card options | `GET`, `PATCH`, `DELETE` `.../pages/default/card-options[/{placement_id}]`; table `factory_page_card_options`; capability `factoryPageCardOptions` | The saved settings of one placement, other than `size`. They include `title` and `footer`. One row per placement holds only the settings someone changed. Reordering the page and editing a card's settings do not conflict. | Proposed (automation#954) | `title`, `footer` or other settings in the layout's `view`; options keyed by `card_id` |
| library | All the cards: the declared cards and the platform cards | Cards that can be added. A card stays in the library after it is placed, so it can be placed again. | Decided (OHE-4444; #20910, Canvas #20944, draft) | "the declared cards with no placement on the page" |
| card picker | UI only | The panel in edit mode that shows the library | Decided | |
| page window | `window` on the page | The window a card uses when its view has no `window` | Proposed (DRAFT 3) | |
| card origin | `origin`: `platform` `factory` | Whether the platform or the factory plugin supplies the card | Proposed | `source`, `builtin`, `automation` |

Each page's layout is shared by everyone. People who can manage automations can edit it (OHE-4444).

UI labels that differ from the wire name:

- The nav item is "Overview", because the Automations page already has the heading "Dashboard".
- "Edit layout" and "Reset to default" stay.
- "Add cards" is the card picker.
- "Small", "Tall", "Large", "Full width" for `size`.
- "n = 70" for `count`.

## 8. Open decisions

1. **The `full` size.** Decided: `full` for 4 columns × 3 rows, with `wide` kept for a later 4 × 2. The layout API uses it (OHE-4483, automation#930).
2. **Which sizes a card can take:** from its card type, or a `sizes` list in each declaration (Vasco's preview has one).
3. **Where `description` is shown:** as a hint line under the headline, or as a tooltip on the title.
4. **Who owns `target`:** the plugin, the user (the view), or both.
5. **The word "metric".** It is the name of the feature (`factory.metrics`, PRD-214) and of a card type (Metric card). It must not also mean an outcome key. Is the overlap between the feature and the card type acceptable?
6. **Archived DRAFT 2 code in this PR.** Keep the DRAFT 2 components and preview route behind their flag as a record, or remove them before #20068 merges. Either way, they are not moved onto the overview branch.
7. **A Table card when more than one automation writes the key.** "The newest fact" can switch between their tables. Require a `stream_name` on a Table card, or say which write wins.

Settled since the first version of this page: "page" and "layout", not "dashboard". `points` with `time`, not `buckets`. No `latest`, because the newest fact of a table needs no operation. Sparse views on top of `default_view`. The card read takes views.

## 9. Retired names

| Old | New | Where it appears |
| --- | --- | --- |
| `semantics: increment` / `total` | `reporting: events` / `periods` | #874, the DRAFT 1 pages |
| `buckets[{bucket}]`, with a date label | `points[{time}]`, an RFC 3339 instant | automation `main` (aggregate route), until the Fix PR |
| `OutcomeAggregateBucket`, `OutcomeBucketSize`, `aggregate_buckets` | `OutcomeAggregatePoint`, `OutcomeGroupBy`, `aggregate_points` | automation `main`, until the Fix PR |
| `stat`, `time_series`, `table`, `event_table` (card types) | `type: metric` or `table`. A time series is a view with a `chart`. | #874 to #877, DRAFT 2 (archived) |
| `query.source {type, key, stream_name}` | `query.key`, `query.stream_name` | #874 to #877, DRAFT 2 (archived) |
| `operation {type: aggregate, aggregation}` | `operation: sum` and so on | #874 to #877, DRAFT 2 (archived) |
| `operation: {type: latest}` | No operation on a Table card query | #877, DRAFT 2 (archived) |
| `query.window`, `query.result`, `result.bucket {type, unit}` | `view.window`, `view.group_by` | #874 to #876, DRAFT 2 (archived) |
| `dashboard_hint {order, size}` | `default_view`. The order of the declarations is the default order. | #874, OHE-4444, DRAFT 2 (archived) |
| `display.chart: line` / `bar` | `view.chart: sparkline` / `bars` / `share_bar` / `none` | #876, DRAFT 2 (archived) |
| `display.max_rows` | `view.max_rows` | #877 |
| `up_good` | `up_is_good` | #874 |
| `90d`, `ytd`; `month` as a card bucket | Not in M1 | #874, #876, DRAFT 2 (archived) |
| `display.title` | `title` | DRAFT 3 anatomy sheet |
| descriptor | declaration | #874 to #877, OHE-4442, OHE-4443, OHE-4472, DRAFT 2 (archived) |
| `cardId`, `{cardId, width, height}` | `card_id`, `{card_id, view: {size}}` | OHE-4444 (Devin's comment) |
| dashboard (the saved object) | page and layout | OHE-4442, OHE-4443, the first version of this page |
| `/metrics/reads` | `/pages/{page_id}/reads` | DRAFT 2 (archived), the first version of this page |
| `FactoryCard.kind` | `type` | Vasco's branch |
| `FactoryCard.source: builtin` / `automation` | `origin: platform` / `factory` | Vasco's branch |
| `PlacedCard {id, size}` | placement `{card_id, placement_id?, view: {size}}`. Its other settings are card options (Proposed, automation#954). | Vasco's branch |
| `wide` for 4 × 2 | `wide` is kept for a later 4 × 2. The 4 × 3 size is `full`. | Vasco's branch |
