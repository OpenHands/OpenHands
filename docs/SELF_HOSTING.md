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

## Appendix: ARM64 VMs (e.g. an OCI `A1.Flex` free-tier instance)

This appendix answers the questions raised when replicating a self-hosted
deployment on an Oracle Cloud Infrastructure `VM.Standard.A1.Flex` instance
(2 OCPUs / 12 GB RAM, arm64). Everything below uses only mechanisms already
documented in this guide and the root [README](../README.md).

### Is arm64 supported?

Yes, on both documented deployment paths:

- **Docker image** — `ghcr.io/openhands/agent-canvas` ships as a multi-arch
  manifest with `linux/amd64` and `linux/arm64` variants, each built natively
  on its own runner (see
  [`.github/workflows/docker.yml`](../.github/workflows/docker.yml)). You can
  verify this on the VM before committing to it:

  ```bash
  docker manifest inspect ghcr.io/openhands/agent-canvas:1.54.0 | grep -B1 -A3 arm64
  ```

- **Host install (`npx`)** — the launcher in step 3 runs Node.js and `uv`,
  and both publish `linux-arm64` builds, so those steps work unchanged on an
  arm64 VM.

### Running the container deployment on the VM

The container deployment is the `docker run` invocation from the root
README's "Option 2: With a Docker Sandbox", adapted for a headless VM: drop
`--rm`/`-it` and add a restartpolicy so it survives crashes and reboots:

```bash
export PROJECTS_PATH="$HOME/projects"   # directory containing your project folders
mkdir -p "$PROJECTS_PATH"
docker run -d --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -e AGENT_CANVAS_ALLOW_LAN_SESSION_KEY=true \
  -v openhands-state:/home/openhands/.openhands \
  -v "${PROJECTS_PATH}:/projects" \
  ghcr.io/openhands/agent-canvas:1.54.0
```

This one image is the whole stack from the diagram above: the agent server,
the automation backend, the static frontend, and the ingress proxy on
`127.0.0.1:8000`. The firewall posture from step 2 applies unchanged — on OCI
that means the security list/NSG: allow inbound 22 from your IP only, keep
8000/18000/18001 private. Reach the UI through an SSH tunnel
(`ssh -L 8000:localhost:8000 <vm>`) or the nginx + TLS front from step 4.

> [!NOTE]
> No Docker Compose file ships in this repository for the Canvas stack (the
> compose file under `examples/acp-docker/` is for a standalone ACP agent
> server, not for this deployment). For Kubernetes, use the
> [`helm/agent-canvas`](../helm/agent-canvas) chart. When you pull a newer
> image tag, keep the same volume mounts so state and upgrades don't drift
> apart.

### What to back up to move an installation

All persisted state lives in the `openhands-state` volume (container path
`/home/openhands/.openhands`), which the entrypoint lays out as:

| Path (inside the volume) | Contents |
| --- | --- |
| `agent-canvas/` | settings, `secret-key.txt`, `api-key.txt`, `automation-kv-secret.txt` |
| `agent-canvas/conversations/` | conversation history |
| `agent-canvas/bash_events/` | bash command history |
| `automation/automations.db` | automation definitions |

Project workspaces are **not** in the volume — they are the host directory
mounted at `/projects` (`$PROJECTS_PATH`). Back that up separately. On the
host-install path (`npx`) the equivalent state lives in `~/.openhands` on the
host. The README documents `docker volume inspect openhands-state` for
inspecting the volume; a tar snapshot works the same way:

```bash
# On the source machine
docker run --rm -v openhands-state:/state -v "$PWD:/backup" alpine \
  tar czf /backup/openhands-state.tar.gz -C /state .
tar czf projects.tar.gz "$PROJECTS_PATH"
```

On a fresh host, restore the volume and start with the same mounts:

```bash
docker volume create openhands-state
docker run --rm -v openhands-state:/state -v "$PWD:/backup" alpine \
  sh -c 'tar xzf /backup/openhands-state.tar.gz -C /state'
# ...then the docker run command from above...
```

After the restored stack starts, open the UI and enter the API key (either the
restored one from `agent-canvas/api-key.txt`, or a fresh value — the README
shows how to print it with
`docker exec <container> sh -c 'cat "$STATE_DIR/api-key.txt"'`). Model
credentials stay in Canvas's state storage (entered through the UI); they are
never baked into the image, the repository, or these docs, and the backup
commands above only move the state volume and your project files.

### Sizing for 2 OCPU / 12 GB RAM

The guide already states that 2 vCPU / 4 GB RAM is plenty for a single user
(step 1), so an A1.Flex free-tier instance with 2 OCPUs / 12 GB RAM exceeds
that; no project-specific resource limits are required. Free-tier A1 capacity
is availability-dependent in your home region — if provisioning is refused for
capacity, retry later or move the shape to a paid tenancy.
