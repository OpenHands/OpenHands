# Evidence for #17948 item 3 — missing automation retried four times

Recorded against the mock Canvas (`npm run dev:mock`, MSW) with headless
Chromium (`automation-404-evidence.mjs`). The detail route was opened at

```
/automations/00000000-0000-0000-0000-000000000404
```

and the mock detail handler (`src/mocks/automation-handlers.ts`) answers an
unknown id with `404` after its normal 200 ms delay.

The `t` offsets are milliseconds from navigation start and include first-load
Vite compilation in the dev server; the meaningful number is the interval
between the first 404 response and the "Automation not found" state.

## Before (`main`, default React Query retries)

`automation-404-before.png` / `.json`

- 4 GET requests, all `404`, at ~0 / +0.97 / +2.8 / +6.3 s after the first.
- "Automation not found" appeared **6318 ms after the first 404**.

## After (this branch, `retry: retryTransientRequest`)

`automation-404-after.png` / `.json`

- 1 GET request, `404`.
- "Automation not found" appeared **228 ms after the 404**.

Transient failures still retry: the hook test drives a `503` and asserts the
initial request plus three retries (4 calls).

## Reproduce

```bash
npm ci
npm run dev:mock
# in another shell, once the server is up:
node .pr/automation-404-evidence.mjs http://127.0.0.1:3001 after
# EXPECT_REQUEST_COUNT=1 is asserted by the script; revert the hook option
# to reproduce the before run (4 requests).
```

Unit test:

```bash
npx vitest run __tests__/hooks/query/use-automation-detail.test.tsx
# 2 passed
```
