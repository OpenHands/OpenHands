# PR status in the Overview: validation (#19644)

Captured on commit 8632ff697, the branch rebased onto `main` 9aa6c2c36 with the
Overview rows reading through main's shared `getPullRequestStatus` and
`usePullRequestStatuses`. Environment: Windows 11, Node 24.22.1, Google Chrome
158 driven by Playwright 1.65.1 (`channel: "chrome"`). Frontend: this branch
via `npm run dev:frontend` with `VITE_BACKEND_HOST=127.0.0.1:18000`.

Backend: `openhands-agent-server` 1.65.0 from PyPI, the version `main` pins,
started the way the dev launcher starts it
(`uvx --from openhands-agent-server==1.65.0 … agent-server --host 127.0.0.1 --port 18000`)
with its own empty state directory, so it holds no GitHub token.

No LLM is involved. The conversation is created through
`POST /api/conversations` with tags `repository=OpenHands/OpenHands` and
`gitprovider=github`, and the Pull Requests drawer lists that repository's real
open pull requests, read from GitHub by Canvas's existing list code.

## Real backend, no GitHub token (agent-server 1.65.0)

`live-agent-server-1.65.0-no-token.png`: 30 rows and 30 status reads, never
more than 4 in flight. The server answers each one
`409 {"detail":{"code":"missing_provider_token","message":"No github token is configured"}}`.
Every row keeps its plain link, no toast appears, and the drawer and Overview
stay usable.

A read with a real GitHub token was not repeated after the rebase: this
backend has none. The states and CI results below come from a stubbed route.

## Status rendering (status route stubbed in the browser)

These captures answer only
`GET /api/git/repositories/{owner}/{repo}/pull-requests/{number}` from
Playwright's `page.route`, 400 ms after each request. The stub cycles open,
draft + pending, open + failing, merged, and closed + no checks, and returns a
409 for every sixth row. Every other request is real, including the pull
request list from GitHub and every other call to the 1.65.0 backend. The
captures show rendering, not live CI data.

- `after-branch-stubbed.png` and `after-branch-stubbed-drawer.png` (default
  dark theme): 25 rows with a state pill and a CI mark, plus 5 link-only rows
  (the 409s). 30 reads, never more than 4 in flight. Row text reads e.g.
  `#20189 chore(deps): … Draft Checks pending`.
- `after-branch-stubbed-light.png`: the Light+ theme (`openhands-color-theme=light-plus`).
- `after-branch-stubbed-300px-drawer.png` and `-light.png`: the drawer at its
  300 px minimum width. Titles truncate; pills and marks stay whole.
- `before-main-stubbed.png` is from before the rebase (`main` 46f20abaf, with
  the same stub): 0 status reads; rows are links only. The drawer's pull
  request rows on `main` have not changed since.

## Earlier checks that still apply

`secret-plumbing-check.txt` was recorded on an agent-server 1.62.0 container
before the rebase. It shows the route reading its token from
Settings → Secrets: with a placeholder value stored as `GITHUB_TOKEN` the
route went from 409 to `502 "GitHub rejected the configured token"`, and back
to 409 once the secret was deleted. That is server behavior, which this branch
does not change.

The earlier capture against agent-server 1.61.0, which has no status route,
is removed: `main` now requires 1.63.1, and the route has existed since
1.62.0.

## Commands (commit 8632ff697)

| Command | Result |
| --- | --- |
| `npm run lint` | exit 0 (0 errors; 125 warnings, none in the files this branch changes) |
| `npm run build` | exit 0 (36 s) |
| `npm run build:lib` | exit 0 (40 s) |
| `node scripts/check-translation-completeness.cjs` | all keys have full locale coverage |
| `npx vitest run __tests__/components/features/conversation/conversation-overview-git-items-panel.test.tsx __tests__/hooks/query/use-pull-request-status.test.tsx` | 23 passed |
| `npx vitest run --maxWorkers=3` over the shared hook's callers and neighbours (`__tests__/components/features/projects`, `__tests__/routes/project.test.tsx`, `__tests__/routes/projects.test.tsx`, `__tests__/components/features/conversation`, `__tests__/utils/pull-request-attention.test.ts`, `__tests__/utils/project-board-group.test.ts`, `__tests__/api/git-provider-items-service.test.ts`, `src/api/no-direct-agent-server-calls.test.ts`) | 67 files, 760 tests passed |
| `npm test -- --maxWorkers=6` | exit 1: 946 of 960 files and 11424 of 11520 tests passed; 13 files (30 tests) failed. None of them covers code this branch changes; see below |

The 13 failing files of the full run, on this Windows machine:

- 11 fail the same way on untouched `main` 9aa6c2c36, run from a separate
  worktree: `control-openhands`, `digitalocean-standin` and
  `restart-rebuild` under `.agents/skills/verify-openhands/scripts/`;
  `vite-config`, `e2e/resolve-affected-tests`,
  `themes/theme-source-guards` and `utils/workspace-file-discovery`; and
  `docker-automation-kv-secret`, `stryker-diff`, `mars-secret-store` and
  `download-node` under `__tests__/scripts/`. They cover scripts and tooling
  (symbolic links, path separators, process handling).
- `__tests__/scripts/restyle-lint.test.ts` and
  `__tests__/scripts/arbitrary-values-lint.test.ts` each had one test hit its
  30 s timeout. The captures above were being taken while the suite ran.
  Rerun alone on this commit, both pass (59 tests).
Red checks, each made by breaking the code and rerunning the two suites in
the fifth row:

| Change | Tests that fail |
| --- | --- |
| No local-backend check in `usePullRequestStatuses` | reads nothing on a Cloud backend; reads nothing on no backend |
| Cap raised from 4 to 100 | reads at most four pull requests at a time; never sends a read still waiting |
| `signal` not passed to `getPullRequestStatus` | never sends a read still waiting when its surface goes away |
| Turn not given back when a read fails | gives a failed read's turn to the next pull request (and the tests after it) |
| Provider ignored in `githubPullRequest` | requests no status for GitLab merge requests |
| Repository shape ignored in `githubPullRequest` | requests no status for a repository that is not owner/repo |
| States always stale, so never shared | reads a pull request once when a project lists it too; reads a pull request once for every surface |
| Unknown state or checks value not tolerated by the row | keeps the plain link for a state Canvas cannot label; for an answer that is not a status |
