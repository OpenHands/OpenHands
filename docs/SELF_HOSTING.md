# Self-Hosting Agent Canvas on a Virtual Machine

This guide walks through running Agent Canvas on a virtual machine (VM) so you
can reach it from anywhere via a browser.

> [!WARNING]
> Agent Canvas drives an agent that can read and write the filesystem of the
> machine it runs on, execute shell commands, and reach the network. Anyone who
> can talk to the agent server can do the same. **Treat the VM as you would any
> machine that holds production credentials**, and lock it down before exposing
> it to the public internet.

## Quickstart

1. **Provision a machine** — a cloud VM or dedicated hardware (Mac Mini, NUC, etc.)
2. **Secure the machine** — lock down the network firewall
3. **Run Agent Canvas** — generate a key with `openssl rand -base64 32`, then `export LOCAL_BACKEND_API_KEY=<key>` and `npx @openhands/agent-canvas --public`
4. **(Optional) Get a domain** — point a domain at the machine with nginx + Let's Encrypt for TLS
5. **(Optional) Connect locally** — add the remote as a backend in your local Agent Canvas

## Details

The deployment model:

```mermaid
flowchart LR
    user(["🧑 You"])
    subgraph vm["Your VM (single host)"]
        direction LR
        nginx["nginx :443<br/>(TLS)"]
        ingress["Ingress proxy<br/>127.0.0.1:8000"]
        static["Static server<br/>:3001"]
        agent["Agent server<br/>:18000<br/>(LOCAL_BACKEND_API_KEY)"]
        automation["Automation backend<br/>:18001"]
        nginx --> ingress
        ingress -- "/*" --> static
        ingress -- "/api/*, /sockets" --> agent
        ingress -- "/api/automation/*" --> automation
    end
    user -- "HTTPS / 443" --> nginx
```

`npx @openhands/agent-canvas --public` spins up the static frontend server,
the agent server, and the automation backend, fronted by an ingress proxy on
`127.0.0.1:8000` that routes by path. nginx only needs to know about that
single ingress port.

The `--public` flag enables **public mode**: the API key is _not_ baked into
the frontend. Instead, users see an API key entry screen when they first load
the UI and must paste the `LOCAL_BACKEND_API_KEY` to proceed.

The defenses layered on top of this:

1. **Cloud / network firewall (step 2)** — by default nothing inbound is
   reachable except SSH from your IP. If you do step 4, you additionally open
   80 and 443 (ideally still restricted to your IP allow-list on 443).
2. **`LOCAL_BACKEND_API_KEY` + public mode (step 3)** — every `/api/*` call
   must carry a matching `X-Session-API-Key` header, and the UI requires
   users to enter the key before they can interact with the agent.

## 1. Provision a machine

Any always-on Linux (or macOS) host with a stable network connection will do:

- **A cloud VM** — DigitalOcean, AWS EC2, GCP, Hetzner, Linode, etc.
  Ubuntu 24.04 LTS is a good default. 2 vCPU / 4 GB RAM is plenty for a
  single user.
- **Dedicated hardware** — a Mac Mini, an Intel NUC, a spare laptop.
  Keep in mind that anything reachable from your LAN is part of the threat
  model.

## 2. Secure the machine

> [!IMPORTANT]
> Do this **before** you start the agent server for the first time.

The default posture should be: **nothing inbound is reachable from the public
internet** except SSH (and only from your own IP). All services bind to
`127.0.0.1` (see step 3), but the network firewall is what guarantees no one
else can reach them even if something binds wrong.

Restrict inbound traffic at the cloud-provider / network level (DigitalOcean
Cloud Firewall, AWS Security Group, GCP firewall rule, etc.):

- **Inbound 22 (SSH)** — restrict to your own IP / VPN CIDR.
- **Everything else** — drop. The ingress port (`:8000`), agent server
  (`:18000`), automation backend (`:18001`), and static server (`:3001`)
  must not be reachable from outside the host.

At this point your machine is reachable only over SSH. That's enough to run
the agent (step 3) and access the UI through an SSH tunnel. If you also want
to reach it from a browser without tunneling, you'll open ports 80 and 443
in step 4.

> [!NOTE]
> **The bundled editor shares the canvas's browser origin.** OpenVSCode is
> served under a path prefix (`/vscode` by default) on the proxy port rather
> than on a published port of its own — that is what keeps the deployment to a
> single port, but a path prefix routes requests, it does not isolate them.
> Script running anywhere on that origin, including editor content reached
> through an extension or a compromised asset, can read the canvas's
> `localStorage`, which holds the SESSION API key of _every_ backend registered
> in that browser. Tracked in
> [#16492](https://github.com/OpenHands/OpenHands/issues/16492).

## 3. Run Agent Canvas

Install the prerequisites on the machine. On Ubuntu:

```bash
apt-get update
apt-get install -y curl git
# Node.js 24.x (use nvm, asdf, or NodeSource — whatever you prefer)
# uv (for the agent-server uvx runtime):
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On macOS (Mac Mini, etc.) install Node and `uv` via `brew` instead.

Start Agent Canvas in public mode:

```bash
export LOCAL_BACKEND_API_KEY=$(openssl rand -base64 32)   # generate once; store securely
npx @openhands/agent-canvas --public
```

Using `export` keeps the key out of the process list (`ps aux`). The
`openssl rand -base64 32` command generates a cryptographically random
256-bit key — copy the printed value somewhere safe before proceeding.

This single command downloads the latest release, starts the agent server,
the automation backend, and the static frontend, and fronts them with an
ingress proxy on `127.0.0.1:8000`.

To keep the service running after your SSH session ends, use a process manager.

**Option A — tmux (quick):**

```bash
export LOCAL_BACKEND_API_KEY=<your-saved-key>
tmux new-session -d -s canvas 'npx @openhands/agent-canvas --public'
# Reconnect later with: tmux attach -t canvas
```

**Option B — systemd (recommended for long-term deployments):**

Create `/etc/systemd/system/agent-canvas.service`:

```ini
[Unit]
Description=Agent Canvas
After=network.target

[Service]
Environment=LOCAL_BACKEND_API_KEY=<your-key>
ExecStart=npx @openhands/agent-canvas --public
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Then enable and start the unit:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now agent-canvas
```

> [!WARNING]
> The agent server runs **directly on the host** with full access to the
> machine's filesystem, environment, and network. The firewall (step 2) and
> the `LOCAL_BACKEND_API_KEY` are what stop a stranger from getting that
> same access.

The `--public` flag means anyone who opens the UI must enter the API key
before they can use it. Without `--public`, the key is auto-injected into
the frontend (convenient for local-only use, but unsafe for a
publicly-reachable deployment).

### Hide Add Backend (optional)

To simplify a configured Canvas instance, put this line in the service's
`[Service]` section. Quote the whole assignment so systemd preserves the
double quotes inside the JSON.

```ini
Environment='AGENT_CANVAS_FEATURES={"version":1,"disabled":["backends.add"]}'
```

This hides **Add Backend** in the expanded and collapsed backend selector and
in **Manage Backends**, including its recovery screen. Users can still select
and edit existing backends. Canvas hides Remove on the last backend so users
can repair that connection. First-run backend setup, Cloud sign-in and
DigitalOcean Managed Agents attachment remain available where supported.

Alternatively, save the same JSON in a file and set
`AGENT_CANVAS_FEATURES_FILE=/etc/agent-canvas/policy.json`. Use an absolute
path because the launcher starts the frontend from the install directory.
Choose one source and restart the service to apply changes. The default UI
appears when both variables are unset or the disabled list is empty. The
[catalog](../config/features.json) lists the supported IDs. Invalid settings
prevent the frontend from serving Canvas. The launcher logs the reason on a
`[static]` line.

The policy controls which actions Canvas displays. Agent Server access and
authentication follow the deployment's existing configuration.

### Host folders with the Docker conversation runtime

`OH_CONVERSATION_RUNTIME=docker` runs each conversation in its own container.
That mode also turns **host folder selection off** unless you opt back in:

| Variable | Default | Effect |
| --- | --- | --- |
| `OH_CONVERSATION_RUNTIME` | `local` | `docker` sends each new conversation to its own container. |
| `OH_CONVERSATION_RUNTIME_SELECTABLE` | unset (off) | Whether the backend also offers the `local` runtime. |

With the Docker runtime and `OH_CONVERSATION_RUNTIME_SELECTABLE` unset, the
Agent Server answers `/server_info` with `available_conversation_runtimes: []`.
Canvas reads a Docker runtime without `local` as **isolated**: the workspace
picker becomes read-only, host folders and projects cannot be attached, and
starting a conversation with a host path fails with the isolated-workspace
notice.

Canvas forwards `OH_CONVERSATION_RUNTIME_SELECTABLE` to the Agent Server. Set it
to `true` and the server reports `available_conversation_runtimes: ["local",
"docker"]` again, so the picker lists host folders and the notice disappears:

```bash
export LOCAL_BACKEND_API_KEY=$(openssl rand -base64 32)
OH_CONVERSATION_RUNTIME=docker \
OH_CONVERSATION_RUNTIME_SELECTABLE=true \
  npx @openhands/agent-canvas --public
```

Choosing a host folder only decides where a conversation's files live; the
agent still executes inside that conversation's container.

> [!NOTE]
> The development launchers (`npm run dev`) default to the `0.0.0.0` bind host
> when `OH_CONVERSATION_RUNTIME=docker` or `OH_CONVERSATION_RUNTIME_SELECTABLE=1`
> is set. That pulls in the session-key policy below. Pass `--host 127.0.0.1`
> to keep the loopback default.

### Browser auth when the listener is not loopback

Canvas injects the session API key into the HTML it serves, so a browser that
can reach the listener is already authenticated. That is only safe on a
loopback listener, so `applySessionKeyPolicy()` in `scripts/bind-host.mjs`
refuses to inject it for any other bind host:

- `window.__AGENT_CANVAS_SESSION_API_KEY__` is absent and
  `__AGENT_CANVAS_AUTH_REQUIRED__` is `true`, so every browser — including one
  on the same machine — starts at the API key entry screen, exactly as with
  `--public`.
- Browser state (backends, workspaces, agent profiles, the onboarding flag) is
  scoped to that session, so a page load without the key looks like a fresh
  install until the key is entered again.
- The only explanation is a
  `WARNING: bind host <host> is not loopback; refusing to inject the session API key into HTML.`
  line in the launcher or container logs.

This is the normal outcome for the Docker image, which binds `0.0.0.0` inside
the container so port publishing works. The README quickstart keeps that safe by
publishing the port on `127.0.0.1` only and setting
`AGENT_CANVAS_ALLOW_LAN_SESSION_KEY=true`; leave that variable unset and users
enter the key instead.

Supported patterns:

1. **Keep the listener loopback-only (recommended).** Publish on `127.0.0.1`
   and let nginx, Caddy, or the ingress proxy terminate TLS and forward to it
   (step 4). Browsers reach the proxy, the key stays injected, and the network
   boundary is what protects the listener.
2. **Deliberately opt in on a LAN.** Set
   `AGENT_CANVAS_ALLOW_LAN_SESSION_KEY=true` (or pass
   `--allow-lan-session-key`) and set `LOCAL_BACKEND_API_KEY` to a strong value.
   Anyone who can reach the port then gets a working session without entering
   anything, so only do this behind a network you control.

> [!WARNING]
> Opting in moves the whole trust boundary to the network. The session key
> grants the same agent access described at the top of this page — filesystem,
> shell, and network on the host — so a LAN opt-in is only appropriate when
> every device on that network is trusted as much as the host itself.

## 4. (Optional) Get a domain and put nginx + Let's Encrypt in front

If you want to reach the UI from a browser without an SSH tunnel — for
example, from a phone or a machine you can't easily forward ports from —
point a domain at the host and front it with nginx + TLS. nginx terminates
TLS and forwards to the ingress on `127.0.0.1:8000`.

### Point a domain at the machine

Create an `A` record pointing to the machine's public IPv4 — for example
`canvas.example.com`. Verify DNS has propagated:

```bash
dig +short canvas.example.com
```

### Open ports 80 and 443

Go back to your network firewall and additionally allow inbound:

- **Inbound 80 (HTTP)** — open to `0.0.0.0/0` (required for Let's Encrypt
  HTTP-01 challenges). nginx will redirect all traffic to HTTPS.
- **Inbound 443 (HTTPS)** — restrict to your own IP / VPN CIDR if you can.
  If you need it world-open (e.g. you roam often), `LOCAL_BACKEND_API_KEY`
  is your primary defense.

### Install nginx and certbot

```bash
apt-get install -y nginx certbot python3-certbot-nginx
```

### nginx site config

Drop this at `/etc/nginx/sites-available/canvas.example.com`, replacing
`canvas.example.com` with your domain:

```nginx
server {
    listen 80;
    listen [::]:80;
    server_name canvas.example.com;

    location /.well-known/acme-challenge/ {
        root /var/www/html;
    }

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket / SSE support — required for live agent events.
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }
}
```

Enable, test, and issue a certificate:

```bash
ln -sf /etc/nginx/sites-available/canvas.example.com \
       /etc/nginx/sites-enabled/canvas.example.com
nginx -t && systemctl reload nginx

certbot --nginx -d canvas.example.com \
    --non-interactive --agree-tos \
    --email you@example.com \
    --redirect
```

`certbot` adds the `listen 443 ssl` block, a 301 redirect from HTTP to
HTTPS, and installs a systemd timer for auto-renewal.

### Verify

```bash
curl -I https://canvas.example.com/      # → 200 (shows API key entry screen)
curl -I http://canvas.example.com/       # → 301 to https
```

If you see `502 Bad Gateway`, the app on `127.0.0.1:8000` is down — check
whether the `npx` process is still running.

Open `https://canvas.example.com/` in a browser, enter your
`LOCAL_BACKEND_API_KEY`, and confirm that you land in Agent Canvas.

## 5. (Optional) Connect your local Agent Canvas to the remote machine

If you already run Agent Canvas locally, you can register the remote machine
as an additional backend and switch between local and remote from the UI.

1. In your local Agent Canvas, open **Manage backends** → **Add a backend**:
   - **Host Name** — anything memorable, e.g. `my-vm`.
   - **Host** — the URL from step 4, e.g. `https://canvas.example.com`.
     If using an SSH tunnel instead, use `http://localhost:8000`.
   - **Session API key** — the `LOCAL_BACKEND_API_KEY` you chose in step 3.
2. Save. The new backend should show as "Connected". Pick it from the
   backend switcher to talk to the remote machine.
