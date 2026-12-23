# Verification ledger — run members-1

Revision `53747f645d12a18b6018ba5f4928dc6b4256b9d1`, members mode, Agent Server 1.72.0, base http://127.0.0.1:18800.

Checks: 44 — pass 41, fail 0, blocked 0, not-run 3, xfail 0, xpass 0. Families: 2.

## Families

| Family | pass | fail | blocked | not-run | xfail | xpass |
|---|---|---|---|---|---|---|
| F34 | 25 | 0 | 0 | 1 | 0 | 0 |
| F35 | 16 | 0 | 0 | 2 | 0 | 0 |

## Checks

| Feature/check | Entry point | Expected → actual | Result | Note | Evidence |
|---|---|---|---|---|---|
| F34.front-entry | scratch front with a credential-free upstream | 503 keeps /api closed → not driven | not-run | the scratch-front 503 and public-origin no-local-link checks were not run live |  |
| F35.list | members.sqlite rows by GitHub ID | qa-seeded name and github:999999999 → not driven | not-run | the never-signed-in GitHub-ID rows part of the recipe was not run; the rest of the list was |  |
| F35.phone | 1180x900 sidebar collapse/expand; reader at phone | same cols/rows; scroll false → not driven | not-run | writer at 1180x900, tablet and phone was run; the sidebar toggle and reader parts were not |  |
| F34.agent-key-browser | /auth/key-session in browser | agent session, no key in page, no token, read view → as expected (.pr/member-sign-in-verify/13-agent-key-browser.txt) | pass |  |  |
| F34.agent-keys | stand-in key write/read; curl | Bearer swap, read 403 on write, revoke closes socket → as expected (.pr/member-sign-in-verify/05-token-swap-and-keys.txt, 12) | pass |  |  |
| F34.agent-server-token | second-device curl | cookie 200, none 401, session key passes through → as expected (.pr/member-sign-in-verify/05-token-swap-and-keys.txt, 12) | pass |  |  |
| F34.front-entry | launch --members; ps, stack.log, curl | front on public port, no automation, trust + session key on agent-server → as expected (.pr/member-sign-in-verify/01-front-entry.txt) | pass |  |  |
| F34.guest | Members Guest enable/disable; PATCH guest | guest true/false, 404 when off, sessions end → as expected (.pr/member-sign-in-verify/08-members-page.txt, 10) | pass |  |  |
| F34.invite-redemption | Google invite as other, unverified, right person, again | texts and QA Google:read → as expected (.pr/member-sign-in-verify/09-invite-google-and-guest.txt, 06) | pass | qa-invitee GitHub write invite not run |  |
| F34.keyless-member | after sign-in | no API-key screen; default-local with empty key → as expected (.pr/member-sign-in-verify/02-local-link.txt, 04) | pass |  |  |
| F34.keyring-secrets | secret-tool clear / secrets.mjs set; restart | providers [google], begin 404; back with same kid → as expected (.pr/member-sign-in-verify/15-keyring.txt) | pass |  |  |
| F34.local-link | control-openhands login / login --print-link | 302 + HttpOnly cookie once, then 401; This computer write → as expected (.pr/member-sign-in-verify/02-local-link.txt) | pass |  |  |
| F34.member-backend-key | Manage backends > Edit Local (writer), row (Guest) | no key field for writer; no Edit/Remove for Guest → as expected (.pr/member-sign-in-verify/11-guest-view-and-backends.txt) | pass | desktop only; phone not run |  |
| F34.member-refused | SCOPES_0=api restart; Look around as guest | reader 401, member-refused-screen → as expected (.pr/member-sign-in-verify/12-origin-sockets-refusal.txt) | pass |  |  |
| F34.member-sockets | ws + sign-out / agent disable | socket closes 1006 at once → as expected (.pr/member-sign-in-verify/12-origin-sockets-refusal.txt) | pass | role-change socket close not run |  |
| F34.origin-rule | curl + ws with Origin variants | 403 refusals, audit agent_server.refused origin → as expected (.pr/member-sign-in-verify/11-guest-view-and-backends.txt, 12) | pass |  |  |
| F34.read-member-no-setup | invited reader on a reset browser | home-screen, no onboarding/telemetry/checklist → as expected (.pr/member-sign-in-verify/06-invite-reader.txt) | pass | telemetry was already answered on this server, so the unanswered-telemetry case was not shown |  |
| F34.read-only-chat | Guest on /conversations/CID | note in place of composer, history shown → as expected (.pr/member-sign-in-verify/10-read-only-chat.txt) | pass | evidence/F34.read-only-chat/guest-conversation-2.png |  |
| F34.read-only-launcher | qa-reader on / | banner, inert launcher, no folder button → as expected (.pr/member-sign-in-verify/07-reader-views.txt) | pass | no plugin picker on this Home (no plugins); composer and workspace controls checked instead |  |
| F34.refused-sign-in | Sign in with GitHub/Google as stranger, nobody, disabled, unverified | refusal page texts → as expected (.pr/member-sign-in-verify/04-sign-in.txt, 08, 09) | pass |  |  |
| F34.seeded-sign-in | Sign in with GitHub as qa-writer | QA Writer:write, onboarding at Choose your agent → as expected (.pr/member-sign-in-verify/04-sign-in.txt) | pass |  |  |
| F34.sign-in-gate | curl Accept html; browser goto /settings/members | 302 to /auth/sign-in?return_to → as expected (.pr/member-sign-in-verify/04-sign-in.txt) | pass |  |  |
| F34.sign-in-page | /auth/sign-in | heading + GitHub + Google, no guest button → as expected (.pr/member-sign-in-verify/04-sign-in.txt) | pass |  |  |
| F34.sign-out | sign-out eval; restart | 204; sessions survive restart → as expected (.pr/member-sign-in-verify/06, 12) | pass |  |  |
| F34.tokens | /auth/token eval; jwks | write, 3 parts, 15 min; EC P-384 ES384; HttpOnly → as expected (.pr/member-sign-in-verify/04-sign-in.txt) | pass |  |  |
| F34.write-guard | token without X-OH-Auth; sign-out curl | 403; Cross-site request refused. → as expected (.pr/member-sign-in-verify/04-sign-in.txt) | pass |  |  |
| F34.write-log | auth_log.jsonl | jwt lines with name; session_api_key line → as expected (.pr/member-sign-in-verify/05-token-swap-and-keys.txt) | pass |  |  |
| F34.writer-onboarding-once | writer on reset browser before and after llm preset | Choose your agent before; Home and onboarded=1 after → as expected (.pr/member-sign-in-verify/04-sign-in.txt, 16) | pass |  |  |
| F35.agent-keys | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.disable-enable | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.github-invite | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.google-invite | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.guest-toggle | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.guest-view | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.key-only | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.last-writer | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.list | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.nav-entry | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.pending-invites | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.phone | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.read-view | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.role-change | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.session-lost | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
| F35.sign-out-everywhere | Settings > Members | see F35 recipe → as expected (.pr/member-sign-in-verify/08-members-page.txt, 06, 07, 09, 11, 14) | pass |  |  |
