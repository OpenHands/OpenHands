# Member sign-in

Member sign-in lets several people share one Canvas host. People sign in
with GitHub or Google and are **members** with one of two roles:

- **write**: everything Canvas can do, including the Members page.
- **read**: every conversation, project and setting can be read, nothing can
  be changed. The agent server refuses every write with `403`.

There is no ownership: a write member can change everything, a read member can
read everything. Agents and automations are members too: a write member makes
an **agent key** on the Members page (read or write), and the agent sends it
as `Authorization: Bearer ohk_…`. **Guest** is a read member that is always
listed on the Members page; it starts off, and a write member turns it on so
anyone can look around without an account.

Member sign-in is opt-in. Without `--members`, Canvas runs exactly as before,
with the session API key.

## How it works

`front/server.mjs` (the front) takes the ingress's port. It serves sign-in and
the members API under `/auth`, sends a page navigation without a session to
sign-in, and forwards everything else. The pages and the agent server listen
on loopback behind it.

The page never holds a key or a token. On every request the front forwards to
the agent server, it checks the member's session cookie and sends a
15-minute JWT in its place (`scope: api` for write, `api:read` for read, with
the member's name). The agent server verifies it with the front's public key
(`OH_AUTH_PUBLIC_KEYS_0_*`, set by the launcher), checks the role of each
route and socket frame, and writes one line per write to `auth_log.jsonl` in
its state folder. Sign-out, a role change or a disabled member ends access at
once, open sockets included.

The session API key keeps working beside it, for scripts and SDK clients: a
request that brings `X-Session-API-Key`, or a socket that sends the key in its
first frame, goes on as it came and the agent server checks it.

## Run it

```bash
npx @openhands/agent-canvas --members
# or, from a checkout
npm run dev -- --members
npm run dev:static -- --members
```

On a loopback bind the launcher prints a one-time link:

```text
Sign in (one use): http://127.0.0.1:8000/auth/local?link=…
```

Open it to sign in as this computer's write member ("This computer"). Start
Canvas again for a new link. From there, use the Members page to invite people
and make agent keys.

## Sign in with GitHub or Google

For a shared host on a public URL:

1. Register an OAuth app with the callback
   `https://<your host>/auth/github/callback` (GitHub) or
   `https://<your host>/auth/google/callback` (Google).
2. Set the public URL and client ids in the environment:

   ```bash
   OH_CANVAS_PUBLIC_URL=https://openhands.example.org
   OH_CANVAS_GITHUB_CLIENT_ID=…
   OH_CANVAS_GOOGLE_CLIENT_ID=…
   OH_CANVAS_FIRST_MEMBER=github:<numeric GitHub id>   # the first write member
   ```

3. Store the client secrets in the operating system's keyring (macOS Keychain,
   or the Secret Service through `secret-tool` on Linux). They are never read
   from the environment or a file. Run this as the user Canvas runs as; the
   value comes on stdin:

   ```bash
   node auth/secrets.mjs set github-client-secret
   node auth/secrets.mjs set google-client-secret
   node auth/secrets.mjs status
   ```

The members database (`members.sqlite`) and the front's own log
(`audit.jsonl`: sign-ins, member and invite changes, refusals) live in the
launcher's state directory. The token signing key is made on first start and
kept in the same secret store as the other Canvas secrets.

## What member sign-in does not cover yet

These are deliberate cuts, so the first version stays small:

- **DigitalOcean Managed Agents.** You sign in to DigitalOcean directly on
  that backend; member sign-in from this host does not reach it or combine
  with it. The DigitalOcean web bridge is not mounted behind the front.
- **Docker runtimes and the Docker image.** Member sign-in is for the local
  agent server that the launcher starts. Docker runtime routes need write
  access, and read members are not supported there.
- **Automation.** The automation service does not run with `--members`; the
  front answers `/api/automation/*` with `404`.
- **Other backends.** A Cloud or remote backend keeps its own sign-in or key.
  Member handling covers this host's own agent server only.
- **`--public`, `--frontend-only` and `--backend-only`** cannot be combined
  with `--members`.
- **Host-wide file, git and folder routes** (for example the git routes for
  any path on the host, and folder search) are write-only for now. Readers
  read conversation workspaces through the conversation's own routes.
- **Some settings pages** still show their controls to read members; the
  agent server refuses the change with `403`.
