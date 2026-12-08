# Live Canvas evidence — prepended pages survive live-growth trim (option a)

Captured 2026-12-08 against `fix/bounded-event-store` with `npm run dev:mock`
(`http://127.0.0.1:3001`), Playwright/Chromium, 1400x900.

## Scenario (identical for both captures)

1. Open the mock conversation, let its own history load, then clear it through the
   dev store seam `window.__OH_EVENT_STORE__`.
2. `addEvents(tail)` — 2000 live events (`Live event 1` … `Live event 2000`).
3. `addEvents(older, { prepend: true })` — the "load older" page, 50 events
   (`Older page message 1` … `Older page message 50`), all older than the tail.
4. `addEvent` x10 — live flood (`Live flood event 1` … `Live flood event 10`), so
   live-segment events now number 2010.
5. Scroll the chat to the top and capture the rendered list plus
   `useEventStore.getState()` readouts.

The store is driven through the same `addEvents(..., { prepend: true })` path the
"load older" hook uses; the chat itself is the real Canvas UI, not a fixture page.

## Before — `before-prepend-evicted.png` (previous behaviour, commit `07252fb`)

| readout | value |
| --- | --- |
| `events.length` | 2000 |
| `uiEvents.length` | 2000 |
| `eventIds.size` | 2060 |
| prepended events still present | **0 of 50** |
| `events[0]` | `Live event 11` |

The 10 live appends ran `trimToCap`, which head-trimmed to the last 2000 and
evicted the whole prepended page. The chat starts at `Live event 11`.

## After — `after-prepend-protected.png` (this branch)

| readout | value |
| --- | --- |
| `events.length` | 2050 (50 prepended + 2000 live) |
| `uiEvents.length` | 2050 |
| `eventIds.size` | 2060 (nothing removed) |
| `prependedEventIds.size` | 50 |
| prepended events still present | **50 of 50** |
| `events[0]` | `Older page message 1` |
| last event | `Live flood event 10` |

The 10 live appends evicted the 10 oldest *live* events (`Live event 1` …
`Live event 10`) instead; the user's loaded page and its rendered messages are
still there.

## Automated coverage

`npx vitest run __tests__/stores/use-event-store.test.ts` — 20/20 pass, including
the new `live append after a prepend keeps the prepended page`,
`bounds the prepended segment separately from the live cap`, and
`evicted ids still dedupe after a protected prepend is trimmed`.
