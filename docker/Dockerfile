# syntax=docker/dockerfile:1.7

# ═══════════════════════════════════════════════════════════════════════════════
# agent-canvas all-in-one Docker image
#
# Combines three services into a single image:
#   1. Agent Server  — from ghcr.io/openhands/agent-server (upstream SDK image)
#   2. Automation    — installed via pip from openhands-automation
#   3. Frontend      — agent-canvas static build served by Node.js
#
# The entrypoint starts all three services and an ingress proxy that unifies
# them behind a single port (default 8000):
#   /api/automation/*  → automation backend (:18001)
#   /api/*, /sockets   → agent server (:18000)
#   /* (default)       → static frontend + SPA fallback
# ═══════════════════════════════════════════════════════════════════════════════

# ── Build args ────────────────────────────────────────────────────────────────
# No hardcoded defaults — values are derived from config/defaults.json.
# CI passes these via --build-arg; for local builds use:
#   node scripts/docker-build.mjs          (recommended, reads JSON for you)
#   docker build --build-arg AGENT_SERVER_IMAGE=... --build-arg AUTOMATION_VERSION=... -f docker/Dockerfile .
ARG AGENT_SERVER_IMAGE
ARG AGENT_SERVER_VERSION
ARG AUTOMATION_VERSION

# ── Stage 1: Build frontend ──────────────────────────────────────────────────
FROM node:24.22.1-slim AS frontend-build

WORKDIR /build

# Cache-friendly: package files first
COPY package.json package-lock.json ./
RUN npm ci

# Copy everything needed for the build
COPY . .

# Build the static frontend.
# VITE_POSTHOG_API_KEY is a public client key baked into the bundle. CI passes
# production for tagged releases and staging for PR/main images.
# VITE_BASE_PATH is baked into React Router/Vite so the Docker image serves
# Canvas under the Cloud subpath instead of a dedicated hostname.
# VITE_WORKING_DIR is the base directory for per-conversation working dirs. It
# must be absolute and inside a volume so they outlive the container (#18960).
ARG VITE_POSTHOG_API_KEY=""
ARG VITE_POSTHOG_SURVEY_ID=""
ARG VITE_BASE_PATH="/canvas"
ARG VITE_WORKING_DIR="/home/openhands/.openhands/agent-canvas/workspaces"
ENV VITE_POSTHOG_API_KEY=${VITE_POSTHOG_API_KEY}
ENV VITE_POSTHOG_SURVEY_ID=${VITE_POSTHOG_SURVEY_ID}
ENV VITE_BASE_PATH=${VITE_BASE_PATH}
ENV VITE_WORKING_DIR=${VITE_WORKING_DIR}
RUN npm run build

# ── Stage 1b: Generate shell-sourceable defaults from config/defaults.json ──
# This avoids needing jq/python at container runtime to parse the JSON.
FROM node:24.22.1-slim AS config-gen
COPY config/defaults.json /tmp/
RUN node -e " \
  const c = JSON.parse(require('fs').readFileSync('/tmp/defaults.json','utf-8')); \
  const lines = [ \
    'CONFIG_AGENT_SERVER_PORT=' + c.ports.agentServer, \
    'CONFIG_AUTOMATION_PORT=' + c.ports.automation, \
    'CONFIG_PROXY_PORT=' + c.ports.proxy, \
    'CONFIG_VSCODE_PORT=' + c.ports.vscode, \
    'CONFIG_STATE_SUBDIR=' + c.paths.stateSubdir, \
    'CONFIG_CONVERSATIONS=' + c.paths.conversations, \
    'CONFIG_BASH_EVENTS=' + c.paths.bashEvents, \
    'CONFIG_AUTOMATION_DB=' + c.paths.automationDb, \
    'CONFIG_CANVAS_BASE_PATH=' + c.paths.canvasBasePath, \
    'CONFIG_VSCODE_BASE_PATH=' + c.paths.vscodeBasePath, \
    'CONFIG_POSTHOG_API_KEY=' + c.telemetry.posthogApiKey, \
    'CONFIG_POSTHOG_HOST=' + c.telemetry.posthogHost, \
  ]; \
  require('fs').writeFileSync('/tmp/defaults.env', lines.join('\n') + '\n'); \
"

# ── Stage 2: Combined image ──────────────────────────────────────────────────
FROM ${AGENT_SERVER_IMAGE} AS final

ARG AUTOMATION_VERSION
ARG AGENT_SERVER_VERSION
ARG AGENT_SERVER_SDK_GIT_REF=""
ARG OPENHANDS_BUILD_GIT_SHA=unknown
ARG OPENHANDS_BUILD_GIT_REF=unknown
ARG VITE_BASE_PATH="/canvas"
ARG VITE_POSTHOG_API_KEY=""

ARG AGENT_CANVAS_VERSION=dev
LABEL org.opencontainers.image.title="agent-canvas"
LABEL org.opencontainers.image.description="All-in-one agent-canvas: Agent Server + Automation + Frontend"
LABEL org.opencontainers.image.source="https://github.com/OpenHands/OpenHands"
LABEL org.opencontainers.image.version="${AGENT_CANVAS_VERSION}"
LABEL org.opencontainers.image.revision="${OPENHANDS_BUILD_GIT_SHA}"

ENV AGENT_CANVAS_BUILD_GIT_SHA=${OPENHANDS_BUILD_GIT_SHA}
ENV AGENT_CANVAS_BUILD_GIT_REF=${OPENHANDS_BUILD_GIT_REF}
ENV AGENT_CANVAS_BASE_PATH=${VITE_BASE_PATH}
ENV VITE_POSTHOG_API_KEY=${VITE_POSTHOG_API_KEY}

USER root

# Refresh inherited packages so the final image includes available security
# fixes. asyncpg publishes wheels for the supported Python and architectures
# and implements the PostgreSQL protocol directly, so no libpq package is needed.
ARG DEBIAN_SNAPSHOT=20261207T000000Z
RUN if command -v apt-get >/dev/null 2>&1; then \
      printf '%s\n' \
        'Types: deb' \
        "URIs: http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}/" \
        'Suites: trixie' \
        'Components: main' \
        'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
        'Check-Valid-Until: no' \
        '' \
        'Types: deb' \
        "URIs: http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT}/" \
        'Suites: trixie-security' \
        'Components: main' \
        'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
        'Check-Valid-Until: no' \
        > /etc/apt/sources.list.d/debian.sources && \
      apt-get update && \
      apt-get upgrade -y --no-install-recommends && \
      rm -rf /var/lib/apt/lists/*; \
    fi

# Install automation server and the tool models its SDK clients deserialize.
# Match openhands-tools to the SDK already provided by the agent-server image,
# just as the local Canvas launcher does. Pin openhands-agent-server too: it
# arrives via openhands-workspace, and left unpinned the resolver downgraded it
# to dodge an openai conflict (#17531). filelock 4.2.9 is the first patched
# release; require at least that and let the SDK raise the floor (1.65 needs
# >=4.2.12, 1.66 needs >=4.3.1). An exact pin makes every SDK bump unresolvable.
RUN uv pip install --system --no-cache "openhands-automation==${AUTOMATION_VERSION}" "openhands-tools==${AGENT_SERVER_VERSION}" "openhands-agent-server==${AGENT_SERVER_VERSION}" "filelock>=4.2.9" \
    || pip install --no-cache-dir "openhands-automation==${AUTOMATION_VERSION}" "openhands-tools==${AGENT_SERVER_VERSION}" "openhands-agent-server==${AGENT_SERVER_VERSION}" "filelock>=4.2.9"

RUN if [ -n "${AGENT_SERVER_SDK_GIT_REF}" ]; then \
      BASE_GIT_URL="git+https://github.com/OpenHands/software-agent-sdk@${AGENT_SERVER_SDK_GIT_REF}" && \
      uv pip install --system --no-cache --force-reinstall \
        "${BASE_GIT_URL}#subdirectory=openhands-sdk" \
        "${BASE_GIT_URL}#subdirectory=openhands-tools" \
        "${BASE_GIT_URL}#subdirectory=openhands-workspace" \
        "filelock>=4.2.9"; \
    fi

# Drop resolver caches inherited from the base image: scanners inspect cached
# wheels and unpacked distributions even when Python no longer uses them. The
# installers above use --no-cache, so this only hides the base image's caches
# in the final filesystem; their bytes stay in the base layers.
RUN rm -rf /root/.cache/uv /root/.cache/pip \
           /home/openhands/.cache/uv /home/openhands/.cache/pip && \
    python -c 'from importlib.metadata import version; from packaging.version import Version; assert Version(version("filelock")) >= Version("4.2.9"), version("filelock")'

# Copy the frontend build output.
# react-router.config.ts unpacks build/client/ into build/ for non-Vercel builds.
COPY --from=frontend-build /build/build /opt/agent-canvas/frontend

# Copy the static-server scripts and their production runtime deps.
COPY scripts/static-server.mjs /opt/agent-canvas/static-server.mjs
COPY scripts/bind-host.mjs /opt/agent-canvas/bind-host.mjs
COPY scripts/feature-policy.mjs /opt/agent-canvas/feature-policy.mjs
# feature-policy.mjs reads ../config/features.json relative to itself.
COPY config/features.json /opt/config/features.json
COPY scripts/proxy-utils.mjs /opt/agent-canvas/proxy-utils.mjs
# static-server.mjs mounts the MARS web bridge, which pulls in these modules.
COPY scripts/http-body.mjs /opt/agent-canvas/http-body.mjs
COPY scripts/mars-web-bridge.mjs /opt/agent-canvas/mars-web-bridge.mjs
COPY scripts/mars-tunnel-bridge.mjs /opt/agent-canvas/mars-tunnel-bridge.mjs
COPY scripts/mars-api.mjs /opt/agent-canvas/mars-api.mjs
COPY scripts/mars-credentials.mjs /opt/agent-canvas/mars-credentials.mjs
COPY scripts/mars-secret-store.mjs /opt/agent-canvas/mars-secret-store.mjs
COPY scripts/mars-lock-file.mjs /opt/agent-canvas/mars-lock-file.mjs
COPY scripts/mars-oauth.mjs /opt/agent-canvas/mars-oauth.mjs
COPY scripts/mars-session.mjs /opt/agent-canvas/mars-session.mjs
COPY scripts/mars-guest-front.mjs /opt/agent-canvas/mars-guest-front.mjs
COPY scripts/tunnel-client.mjs /opt/agent-canvas/tunnel-client.mjs
COPY scripts/tunnel-registry.mjs /opt/agent-canvas/tunnel-registry.mjs
COPY --from=frontend-build /build/node_modules/ws /opt/agent-canvas/node_modules/ws
COPY --from=frontend-build /build/node_modules/httpxy /opt/agent-canvas/node_modules/httpxy
COPY --from=frontend-build /build/node_modules/sirv /opt/agent-canvas/node_modules/sirv
COPY --from=frontend-build /build/node_modules/@polka /opt/agent-canvas/node_modules/@polka
COPY --from=frontend-build /build/node_modules/mrmime /opt/agent-canvas/node_modules/mrmime
COPY --from=frontend-build /build/node_modules/totalist /opt/agent-canvas/node_modules/totalist
# The agent-server reads public skills from the package the frontend bundles
# (EXTENSIONS_PATH in entrypoint.sh) instead of cloning the extensions repo.
COPY --from=frontend-build /build/node_modules/@openhands/extensions /opt/agent-canvas/node_modules/@openhands/extensions

# Copy the runtime-services-info builder (entrypoint.sh runs it as a CLI to
# emit the agent's <RUNTIME_SERVICES> block; same builder the dev stack uses).
COPY scripts/runtime-services-info.mjs /opt/agent-canvas/runtime-services-info.mjs

# Persisted conversations created before the client_tools migration still
# import canvas_ui_tool by qualname. Keep the compatibility module available;
# new conversations define canvas_ui_control through a JSON client tool.
COPY tools/ /opt/agent-canvas/tools/

# Copy generated defaults.env (from config/defaults.json via config-gen stage)
COPY --from=config-gen /tmp/defaults.env /opt/agent-canvas/defaults.env

# Copy the entrypoint
COPY docker/entrypoint.sh /opt/agent-canvas/entrypoint.sh
RUN chmod +x /opt/agent-canvas/entrypoint.sh

# Pre-create persistence directories with correct ownership so the
# openhands user can write to them even when Docker creates anonymous
# volumes (which default to root).
RUN mkdir -p /home/openhands/.openhands/agent-canvas/conversations \
             /home/openhands/.openhands/agent-canvas/bash_events \
             /home/openhands/.openhands/agent-canvas/workspaces \
             /home/openhands/.openhands/automation \
             /projects \
             /tmp \
             /var/tmp && \
    chmod 755 /home/openhands && \
    chmod 1777 /tmp /var/tmp && \
    chown -R openhands:openhands /home/openhands/.openhands /projects

USER openhands

# Persistence volumes:
#   /home/openhands/.openhands — settings, secrets, conversations, automation DB
#   /projects                  — user code the agent can read/edit
# Bind-mount these for data to survive container restarts:
#   docker run -v ~/.openhands:/home/openhands/.openhands -v ~/projects:/projects ...
VOLUME ["/home/openhands/.openhands", "/projects"]

# The entrypoint starts all services and the ingress proxy.
# Port 8000 is the unified entry point.
EXPOSE 8000

ENTRYPOINT ["tini", "--", "/opt/agent-canvas/entrypoint.sh"]
