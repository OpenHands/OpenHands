# PR status in the Overview: validation (#19644)

Environment: Windows 11, Node 24.22.1, npm 11.12.1, Google Chrome driven by
Playwright 1.65 (`channel: "chrome"`). Frontend: this branch via
`npm run dev:frontend` with `VITE_BACKEND_HOST=127.0.0.1:18000`.
Backends: the official images `ghcr.io/openhands/agent-server:1.62.0-python`
(build `504a88c`, `refs/tags/v1.62.0`) and `:1.61.0-python`, run with
`docker run -p 127.0.0.1:18000:8000 -e OH_SESSION_API_KEYS_0=<key> -e OH_SECRET_KEY=<key>`.
No LLM is involved: the conversation is created through `POST /api/conversations`
with tags `repository=OpenHands/OpenHands` and `gitprovider=github`, and the
Pull Requests drawer lists the repository's real open pull requests from GitHub.

## Real backend, no GitHub token (agent-server 1.62.0)

`live-agent-server-1.62.0-no-token.png`: 30 rows, 30 status requests, each
answered `409 {"detail":{"code":"missing_provider_token","message":"No github token is configured"}}`
by the server. Every row keeps its plain link (`#19741 feat(settings): …`), no
toast, the drawer and Overview stay usable.

## Real backend older than the route (agent-server 1.61.0)

`live-agent-server-1.61.0-no-route.png`: 30 status requests, each `404 {"detail":"Not Found"}`.
Rows render as before, no toast, no version or capability error
(`compatibility.minimumAgentServer` stays 1.59.0).

## Status rendering (status route stubbed in the browser)

No GitHub token was available for this run, so these two captures answer only
`GET /api/git/repositories/{owner}/{repo}/pull-requests/{number}` from
Playwright's `page.route`, cycling open, draft + pending, open + failing,
merged, closed + no checks, and one 409 per six rows. Every other request,
including the pull request list from GitHub, is real. They show rendering,
not live CI data.

- `before-main-stubbed.png` (`upstream/main` 46f20abaf): 0 status requests; rows are links only.
- `after-branch-stubbed.png` (this branch): 25 rows with a state pill and a CI mark, 5 link-only
  rows (the 409s). Accessible names read e.g. `#19740 chore(deps): bump framer-motion from 14.9.1 to 14.10.1 Draft Checks pending`.
- `after-branch-stubbed-300px-drawer.png`: the drawer at its 300 px minimum; titles truncate, pills and
  marks stay whole.

The captures above were taken on 82c6a9225, except `live-agent-server-1.61.0-no-route.png`,
which was taken on 53c6890c4. The only later change caps concurrent status requests and adds a
timeout; it does not change what a 404 renders.

## Commands (on 82c6a9225 unless noted)

| Command | Result |
| --- | --- |
| `npm run lint` | exit 0 (0 errors; the 133 warnings exist on `main`) |
| `npm run build` | exit 0 |
| `npm run build:lib` | exit 0 on `main`. On this branch the Vite stage finished, but the trailing `tsc -p tsconfig.lib.json` stage ended with exit 127 while the machine was low on memory. **Needs a rerun.** |
| `node scripts/check-translation-completeness.cjs` | all keys have full locale coverage |
| `npx vitest run __tests__/components/features/conversation/conversation-overview-git-items-panel.test.tsx` | 12 passed. With the panel change reverted, 8 fail; with the in-flight cap removed, the cap test fails. |
| `npm test` | 10618 passed, 28 failed (13 files). 12 of those files also fail on unmodified `main` in this Windows environment (symlink EPERM, path separators, 30 s timeouts). The other one, `electron-builder-config.test.ts`, timed out under load and passed when rerun alone. |
