#!/usr/bin/env bash
# Repro for #20742: start the agent-server version Canvas pins on an empty
# settings dir, then run the real Canvas hooks against it (repro.test.tsx).
# Exit 0 = chats from `default` still work after a refused LLM-profile delete.
# Usage, from the repo root after `npm ci && npm run make-i18n`:
#   bash .pr/refused-llm-delete-default/run.sh
set -euo pipefail

version=$(node -p 'require("./config/defaults.json").versions.agentServer')
port=${REPRO_PORT:-18742}
state=$(mktemp -d)
mkdir -p "$state/settings"

OH_PERSISTENCE_DIR="$state/settings" OH_SECRET_KEY=$(openssl rand -hex 32) \
  OPENHANDS_SUPPRESS_BANNER=1 \
  uvx --python 3.12 --from "openhands-agent-server==$version" \
  agent-server --host 127.0.0.1 --port "$port" >"$state/server.log" 2>&1 &
server_pid=$!
trap 'kill $server_pid 2>/dev/null; rm -rf "$state"' EXIT

for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$port/alive" >/dev/null && break
  sleep 1
done
echo "agent-server $version on :$port"

REPRO_AGENT_SERVER_URL="http://127.0.0.1:$port" \
  npx vitest run .pr/refused-llm-delete-default/repro.test.tsx
