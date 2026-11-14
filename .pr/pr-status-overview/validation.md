# PR status in the Overview: validation (#19644)

Captured on commit 9bb4ba2e1. Environment: Windows 11, Node 24.22.1, npm
11.12.1, Google Chrome driven by Playwright 1.65 (`channel: "chrome"`).
Frontend: this branch via `npm run dev:frontend` with
`VITE_BACKEND_HOST=127.0.0.1:18000`.

Backends: the official images `ghcr.io/openhands/agent-server:1.62.0-python`
(build `504a88c`, `refs/tags/v1.62.0`) and `:1.61.0-python`, run with
`docker run -p 127.0.0.1:18000:8000 -e OH_SESSION_API_KEYS_0=<key> -e OH_SECRET_KEY=<key>`.

No LLM is involved. The conversation is created through
`POST /api/conversations` with tags `repository=OpenHands/OpenHands` and
`gitprovider=github`, and the Pull Requests drawer lists that repository's real
open pull requests, read from GitHub by Canvas's existing list code. Captures
leave out the sidebar.

## Real backend, no GitHub token (agent-server 1.62.0)

`live-agent-server-1.62.0-no-token.png`: 30 rows, 30 status requests. The
server answers each one with
`409 {"detail":{"code":"missing_provider_token","message":"No github token is configured"}}`.
Every row keeps its plain link, no toast appears, and the drawer and Overview
stay usable.

## Real backend older than the route (agent-server 1.61.0)

`live-agent-server-1.61.0-no-route.png`: 30 status requests, each answered
`404 {"detail":"Not Found"}`. Rows render as before, with no toast and no
version or capability error. `compatibility.minimumAgentServer` stays 1.59.0.

## The route reads the token from Settings → Secrets

`secret-plumbing-check.txt`: on the 1.62.0 container, a placeholder value
(deliberately not a credential) was stored as `GITHUB_TOKEN` through
`PUT /api/settings/secrets`, the endpoint Canvas's Settings → Secrets uses.
The route went from 409 to
`502 "GitHub rejected the configured token"`; after the secret was deleted it
returned 409 again. A live run with a real token is still pending.

## Status rendering (status route stubbed in the browser)

These captures answer only
`GET /api/git/repositories/{owner}/{repo}/pull-requests/{number}` from
Playwright's `page.route`. The stub cycles open, draft + pending,
open + failing, merged, and closed + no checks, and returns a 409 for every
sixth row. Every other request is real, including the pull request list from
GitHub. The captures show rendering, not live CI data.

- `before-main-stubbed.png` (`upstream/main` 46f20abaf): 0 status requests;
  rows are links only.
- `after-branch-stubbed.png` and `after-branch-stubbed-drawer.png` (default
  dark theme): 25 rows with a state pill and a CI mark, plus 5 link-only rows
  (the 409s). Accessible names read e.g.
  `#19743 fix(settings): … Draft Checks pending`.
- `after-branch-stubbed-light.png`: the Light+ theme (`openhands-color-theme=light-plus`).
- `after-branch-stubbed-300px-drawer.png` and `-light.png`: the drawer at its
  300 px minimum width. Titles truncate; pills and marks stay whole.

Phone widths are not shown: below the `md` breakpoint Canvas does not render
the Overview column, so the drawer cannot be opened there.

## Commands (commit 9bb4ba2e1)

| Command | Result |
| --- | --- |
| `npm run lint` | exit 0 (0 errors; the 133 warnings also exist on `main`) |
| `npm run build` | exit 0 (63 s). Two earlier runs on this commit failed in React Router's SPA prerender step (`Prerender: Request failed for /: The operation was aborted due to timeout`, default timeout 10 s, no retries). Both ran while the machine was heavily loaded: the client bundle took 1m53s–2m12s, against 29 s in the passing run. Unmodified `main` passed once under the same load (142 s). The failure looks load-related, not caused by this change |
| `npm run build:lib` | exit 0 (163 s; also 106 s on 7532087b6). An earlier exit 127 happened when the machine stopped the process for low memory |
| `node scripts/check-translation-completeness.cjs` (pre-commit) | all keys have full locale coverage |
| `npx vitest run __tests__/components/features/conversation/conversation-overview-git-items-panel.test.tsx` | 14 passed. Red checks: with the panel wiring reverted, 8 fail; with the cap removed, the in-flight test fails; without passing the abort signal, the drawer-close test fails |
| `npm test` | Not rerun in full on this commit: the machine stopped the full suite twice for low memory. On 82c6a9225 it gave 10618 passed and 28 failed; every failing file also fails on `main` in this Windows environment (symlink EPERM, path separators, 30 s timeouts) or passed when rerun alone. On this commit, `npx vitest run --maxWorkers=2` over the affected suites (`__tests__/components/features/conversation/`, the agent-server direct-call guard, the git service tests, `__tests__/i18n`) gave 334/335 passed; the one failure, a 30 s timeout in `library-namespace`, also fails on `main` |
