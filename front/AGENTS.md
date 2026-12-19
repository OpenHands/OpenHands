# The front

With member sign-in on (`--members`, see `docs/MEMBER_SIGN_IN.md`),
`front/server.mjs` is the one process people reach, in place of the ingress.
People sign in (on loopback also through the launcher's one-time link,
`GET /auth/local`), agents use keys made on the Members page, and scripts may
still bring the stack's session key, which the front passes on for the
agent-server to check. It is a front door: a standalone process that owns who
you are, talks to the agent-server only over its REST and socket API, and
keeps no state about conversations. Without `--members` it does not run.

## What it owns

- `/auth/*`: sign-in, invites, guest, the members API, tokens, JWKS
  (`auth/index.mjs`).
- The page guard: a navigation without a session goes to sign-in.
- The gates (`auth/gate.mjs`): a member's session cookie becomes a 15-minute
  agent-server token on `/api` requests and sockets, the exact-Origin rule on
  writes and sockets, and the member socket sweep. `/api/automation/*`
  answers 404: automation is not running behind the front.
- The members database, sessions, signing key and provider secrets. No other
  process reads them.

## What it does not own

- Pages. Static files, `index.html` injection and the SPA fallback stay in the
  upstream `scripts/static-server.mjs` (or the dev server), unchanged. The
  front forwards to it with `--default`.
- Conversations, events, files and the roles of routes. Those are the
  agent-server's, which stays a thin REST interface over the SDK.
- Upstream files in `scripts/`. Import their helpers (`proxy-utils.mjs`,
  `bind-host.mjs`) rather than adding hooks to them, so they merge cleanly
  from upstream. The dev launchers start the front through `front/launch.mjs`
  (agent-server trust, the one-time link, the secret hand-off). No page
  carries a key.
- The write log of agent-server writes. The agent-server keeps it
  (`auth_log.jsonl` in its state folder, `OH_PERSISTENCE_DIR`), with the
  member's name from the token; the front's `audit.jsonl` holds sign-ins,
  member and invite changes and refusals.

## Layout

| Folder   | Role                                      |
| -------- | ----------------------------------------- |
| `front/` | the process: routing, listening, start-up |
| `auth/`  | library: sign-in, members, tokens, gates  |

## Rules

- Behind the front, the agent-server and the pages listen on loopback only.
  A route that reaches the agent-server without passing the front gives
  members a 401 and gives nobody else anything they should have.
- Before each protected request or WebSocket upgrade, the front checks an
  unauthenticated API request on a dedicated HTTP/1.1 keep-alive connection.
  Agent Server must keep that connection open for the forward.
- Only the `/api` upstream gets a member's token. Other routes get the
  request with the session cookie taken off and nothing added.
- With members on, the DigitalOcean web bridge, Docker runtimes and image, and
  the automation service are not supported. These are deliberate cuts, listed
  in `docs/MEMBER_SIGN_IN.md`.
