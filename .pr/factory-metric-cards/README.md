<p align="right"><b>DRAFT 2</b> · <a href="../factory-metrics/DRAFTS.md">how the drafts differ</a></p>

# Factory metric cards: declaration shape, read shape, sample UI

Scope: workstream (a) — how a factory plugin declares metric cards, the API that
reads a card, and the card layout. Dashboard pages and saved layout are OHE-4444
(Vasco). Built on the outcome key contract 1 of [automation#900](https://github.com/OpenHands/automation/issues/900) / [automation#901](https://github.com/OpenHands/automation/pull/901) and
the design sheet on `docs/factory-metrics-design-discussion` ([OpenHands#20068](https://github.com/OpenHands/OpenHands/pull/20068)).

This is DRAFT 2. DRAFT 1 is the design sheet in `../factory-metrics/`. `../factory-metrics/DRAFTS.md` lists how the two differ.

TypeScript source of truth for both shapes: `src/types/factory-metrics.ts`.

## 1. Where things are declared

This follows the model in [automation#873](https://github.com/OpenHands/automation/issues/873) (streams) and [automation#874](https://github.com/OpenHands/automation/issues/874) (cards):
"`key` identifies what was measured. `stream_name` identifies the logical
automation/factory component that produced it." [automation#874](https://github.com/OpenHands/automation/issues/874) also says "Automations
define outcome keys and emit facts. The factory spec defines which metric cards
exist." Neither ticket says how a key gets defined, so this proposal adds that piece.

| Thing | Declared by | Where |
| --- | --- | --- |
| Outcome stream name | automation plugin | `automation.outcomes.stream_name` (exists, [automation#879](https://github.com/OpenHands/automation/pull/879)) |
| Outcome keys it writes (`type`, `kind`, `reporting`, `grain`, `shape`, `columns`) | automation plugin | **new** `automation.outcomes.keys` |
| The factory key registry | the service, at install | union of member `outcomes.keys`; replaces hand registration by `PUT /factories/{id}/outcome-keys/{key}` |
| Metric cards | factory plugin | **new** `factory.metrics.cards[]` ([automation#874](https://github.com/OpenHands/automation/issues/874)) |
| Card placement | the user | dashboard layout (OHE-4444); `dashboard_hint` is used until a layout exists |

### Why keys go on the automation plugin

- **The code that writes a key carries its definition.** An automation plugin
  can join any factory and bring its keys with it. The factory doesn't need to
  know in advance what its members write.
- **The stream is the namespace.** Facts are already tagged with the writer's
  stream (`outcome_router.py` copies `automation.outcome_stream_name` onto each
  fact), so two automations writing `open_prs` never mix in the data. A card
  picks one with `source.stream_name`, or leaves it out for the factory total.
  No automation slugs are needed.
- **Keys are a shared vocabulary.** [automation#873](https://github.com/OpenHands/automation/issues/873)'s example has `triage`, `pr-to-issue`
  and `release-notes` all writing `items_completed`. That only adds up if every
  member means the same thing by it, so the registry holds one definition per
  key per factory.

### Install-time merge (`mergeOutcomeKeys`)

1. Read `outcomes.keys` from every member plugin. An omitted `kind` and
   `reporting` take the contract 1 defaults (`flow`, `events`).
2. When members declare the same key with the same meaning (`type`, `kind`,
   `reporting`, `grain`, `shape`), it is registered once.
3. When members declare the same key with different meanings, preflight is
   refused with `outcome_key_conflict`, naming every member and its definition.
4. Record which keys each stream declares. Card preflight then refuses
   `unknown_stream` and `key_not_in_stream` ([automation#874](https://github.com/OpenHands/automation/issues/874): "Validate optional
   `stream_name` references at least one stream declared by a member
   automation").
5. When a member update changes a key that already has facts, it gets the same
   409 the PUT gives today. Column titles are display-only and should be
   allowed to change (see finding 4).

Reference implementation: `src/utils/factory-metrics/merge-outcome-keys.ts`.
`__tests__/utils/factory-metrics-manifest.test.ts` merges the sample factory
below and checks that it produces exactly the registry the live service
accepted.

### Escape hatches, deferred until a real conflict appears

- A factory member could map a key name, e.g.
  `{"id": "triage", "outcome_key_map": {"items_completed": "triage_items"}}`,
  and the service would rename the key at submit. The automation's code would
  not change. This adds a layer to debug, so it waits.
- The factory spec could declare keys that no member writes (for example, ones
  filled by the service itself). Nothing needs this yet.

### Both new blocks need an automation change

`AutomationPluginOutcomes` and `FactoryPluginDefinition` are both
`extra="forbid"`, so today a manifest cannot carry `outcomes.keys` or `metrics`.

### Sample factory

`sample-factory/` is a complete factory with two members:

```
sample-factory/
  .plugin/plugin.json                      factory: members + metrics.cards[] (10 cards)
  automations/code-review/.plugin/plugin.json   stream code-review, 6 keys
  automations/issue-to-pr/.plugin/plugin.json   stream issue-to-pr, open_prs + merged_daily
```

Both members declare `open_prs` with the same meaning, so it merges. The
"PRs awaiting review" cards read it without a stream, which gives the factory
total. "Merged, last 7 whole days" reads `merged_daily` from `issue-to-pr` only.

```jsonc
// automations/code-review/.plugin/plugin.json (excerpt)
"automation": {
  "schema_version": "openhands.automation.plugin.v1",
  "outcomes": {
    "stream_name": "code-review",
    "keys": {
      "prs_merged":    { "type": "number" },
      "review_passed": { "type": "boolean" },
      "open_prs":      { "type": "number", "kind": "level", "reporting": "periods", "grain": "hour" },
      "open_prs_table": { "type": "json", "shape": "table.v1",
        "columns": [{ "name": "pr", "title": "PR", "type": "string" }, ...] }
    }
  }
}

// .plugin/plugin.json of the factory (excerpt)
"factory": {
  "schema_version": "openhands.factory.plugin.v1",
  "automations": [
    { "id": "review", "plugin": { "repo_path": "automations/code-review" } },
    { "id": "issues", "plugin": { "repo_path": "automations/issue-to-pr" } }
  ],
  "metrics": {
    "cards": [
      {
        "id": "prs-merged-7d",
        "title": "PRs merged, 7 days",
        "type": "stat",
        "query": {
          "source": { "type": "outcomes", "key": "prs_merged", "stream_name": "code-review" },
          "operation": { "type": "aggregate", "aggregation": "sum" },
          "window": "7d",
          "compare": "previous_window",
          "result": { "type": "scalar" }
        },
        "display": { "format": "number", "unit": "PRs", "direction": "up_is_good" },
        "dashboard_hint": { "order": 10, "size": "small" }
      }
    ]
  }
}
```

The manifest's cards are the UI fixture's cards (a test keeps them equal),
except `open-prs-sum`. That card would be refused at preflight, so it exists
only to show the error state.

## 2. Card descriptor

| Field | Values | Notes |
| --- | --- | --- |
| `type` | `stat`, `time_series`, `table`, `event_table` | Render family. `breakdown` is reserved until outcome dimensions can be grouped (design gap). |
| `query.operation` | `aggregate{aggregation}`, `ratio{numerator,denominator}`, `latest`, `list` | `ratio` is one boolean key, e.g. `count_true / count`. `latest` reads the newest `table.v1` value. |
| `query.window` | `24h 7d 30d 90d ytd all` | Absent = follows the dashboard window. Present = pinned. Answers design Q2. |
| `query.compare` | `previous_window` | Same-length window just before. |
| `query.result` | `scalar`, `time_series{bucket:{type:"time",unit}}`, `table`, `rows{limit,order}` | Must match `type` (`stat→scalar`, …). |
| `display.format` | `number currency percent duration` | Plus `currency`, `precision`, `unit`. |
| `display.direction` | `up_is_good down_is_good neutral` | Colours the delta only. |
| `display.chart` | `sparkline line bar` | `sparkline` forces size small. |
| `link.url` | URL | Makes the whole card one link. |
| `dashboard_hint` | `{order, size: small|tall|large}` | Same size words as OHE-4444's layout. |

### Preflight rules (`validateDescriptor`)

The spec preflight must refuse a card the read would refuse. The UI copy of the
rules is `src/utils/factory-metrics/validate-descriptor.ts`; problem codes:

`unknown_key`, `unknown_stream`, `key_not_in_stream`, `aggregation_not_allowed` (same table as `allowed_aggregations`
in [automation#901](https://github.com/OpenHands/automation/pull/901)), `result_not_allowed`, `ratio_needs_boolean`, `table_needs_shape`,
`window_not_whole_periods` (a periods key with `grain: week` and a `30d`
window), `bucket_finer_than_grain` (daily buckets of a weekly key).

## 3. Read API

`GET /api/automation/v1/factories/{id}/metrics/reads?window=30d[&card_id=…]`
returns one entry per card. A refused card does not fail the batch:

```jsonc
[
  { "card_id": "prs-merged-7d", "as_of": "2026-12-16T15:00:00Z",
    "result": { "type": "scalar", "value": 18, "count": 18,
      "window":   { "label": "7d", "since": "…12-09T15:00Z", "until": "…12-16T15:00Z" },
      "previous": { "value": 21, "count": 21, "window": { … } } } },
  { "card_id": "prs-merged-per-day", "as_of": "…",
    "result": { "type": "time_series", "value": 82, "count": 82, "window": { … },
      "bucket": { "type": "time", "unit": "day" },
      "points": [ { "time": "2026-11-17T00:00:00Z", "value": 2, "count": 2 }, … ] } },
  { "card_id": "open-prs-table", "as_of": "…",
    "result": { "type": "table", "columns": [{ "name": "pr", "title": "PR", "type": "string" }, …],
      "rows": [[{ "v": "#1420", "href": "…/pull/1420" }, "open", 4], …], "total_rows": 15 } },
  { "card_id": "open-prs-sum", "as_of": "…",
    "error": { "code": "aggregation_not_allowed", "message": "sum does not apply to …" } }
]
```

The server resolves windows (so every card on a page agrees on "now"), computes
`previous`, divides ratios, and returns every bucket of a series (empty buckets
are `value: null` for a level, `0` for a flow). The realtime stream (OHE-4442)
can push the same entry shape per card.

## 4. How the shapes were checked

`seed.py` installs a factory on a local automation service at [automation#901](https://github.com/OpenHands/automation/pull/901) (SQLite,
local mode), submits 60 days of facts for six keys, and records each read the
cards need in `reads.json`. `gen_fixture.py` turns those answers into
`src/fixtures/factory-metric-cards/checked-reads.ts`, so every number on the
preview is a number the service returned. The one refusal shown on the preview
is the service's own 422 text.

The seed registered keys by hand with `PUT /outcome-keys/{key}`, because the
service does not read `outcomes.keys` yet. The manifest test checks that
merging the sample members' declarations gives exactly those registered keys.

The seed's automations were created directly, not from plugin specs, so its
facts carry no `stream_name`. The service sets a stream only for plugin-spec
automations. The seed's reads therefore use no stream filter. That gives the
same numbers as the cards' filtered reads, because each stream-filtered key in
the sample has one writer: `prs_merged` comes only from code-review and
`merged_daily` only from issue-to-pr. Seeding through `/plugin-spec`
installs would let the reads use the filter itself.

The `/metrics/reads` endpoint does not exist yet. The fixture is what it should
return, composed from today's `/outcomes/aggregate` and `/outcomes/values`
calls.

## 5. Findings from testing against [automation#901](https://github.com/OpenHands/automation/pull/901)

1. **A series needs an empty-bucket fill.** `/outcomes/aggregate?group_by=day`
   returns only buckets with facts (28 of 30 days). The card read must fill the
   gaps, otherwise bars shift and a line hides the gap.
2. **A level cannot be read for "last per day" across automations.** `last`
   with `group_by=day` returned `18` per day: that is the sum of each
   automation's last value (open PRs from two automations), which is right
   for a factory total. Keep it, and document it in the card read.
3. **A table key cannot be read with `last`.** `table.v1` keys are
   `kind: flow` by default, so `/aggregate?operation=last` is refused ("Use one
   of: count"). The card read needs `latest` as its own operation that reads
   `/outcomes/values?limit=1`, or `table.v1` keys default to `kind: level`.
4. **Column `name` is an identifier** (`^[a-zA-Z0-9_.-]+$`). The header comes
   from `columns[].title`. Titles cannot be added once facts exist (the PUT
   returns 409), so the spec must ship titles from the start, or the 409 should
   ignore display-only fields.
5. **Whole periods matter.** `merged_daily` (periods, day) summed over a rolling
   7d window is 20 (six periods); over the last 7 whole days it is 24. The server
   should snap windows of periods keys to whole periods, which is what
   `window_not_whole_periods` guards in preflight.
6. **`avg` of an events level is refused** but `avg` of a periods level is
   allowed; the validator copies this exactly.

## 6. Card UI

- `MetricCardFrame`: padding 16, radius 12, title row, link chevron/arrow,
  heights fixed by the 160px row grid (`metric-card-grid`, 1/2/4 columns).
- `MetricStatBody`: value, unit, delta (`↑/↓/–`, coloured by `direction`,
  percent deltas in points, "No change" under 0.5%), previous value, hint line
  (description, or `x of y` for a ratio).
- `MetricSeriesBody`: SVG sparkline / line / bar with no chart library; line
  breaks at null points; `role="img"` with every point in the label.
- `MetricTableBody`: titled columns, numeric columns right-aligned, cell links,
  "4 of 15 rows".
- States: no data (em dash, never 0), no prior data, per-card error.

Preview: `VITE_FACTORY_METRIC_CARDS_PREVIEW=true npm run dev:mock`, then
`/factories/metric-cards-preview`. Screenshots in `screenshots/`. The preview shows a DRAFT 2 badge at the top right.

## 7. Open for decision

- Keys declared on the automation plugin (section 1), with conflicts refused at
  install: agree, or keep hand registration?
- Whether to add `outcome_key_map` now or wait for a real conflict.
- `table.v1` default kind (finding 3).
- A card without `window` follows the dashboard window; a card with one keeps it.
- `breakdown` cards wait for grouping by dimension.
