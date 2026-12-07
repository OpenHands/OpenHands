#!/bin/bash
# Replays the December 4 breakage (#20321) against this checkout.
#
# Starts `node bin/agent-canvas.mjs` with uv limited to what PyPI had on
# 2026-12-04 18:00 UTC, when opentelemetry-api 1.46.0 was the newest release
# (uv.toml next to this script), then prints the HTTP status and the resolved
# versions of both backends and saves a screenshot of the page.
#
# Usage, after `npm ci && npm run build`:
#   bash .pr/python-constraints/replay.sh <screenshot.png>
# Run it on main for "before" and on this branch for "after".
#
# It uses its own HOME (so its own Canvas state) and ports 8098, 18598 and
# 18599, keeps the uv cache you already have, and stops what it started.
set -u
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:?usage: replay.sh <screenshot.png>}
ingress=8098; backend=18598; automation=18599
work=$(mktemp -d)
mkdir -p "$work/home"

env HOME="$work/home" \
    UV_CACHE_DIR="$(uv cache dir)" \
    UV_PYTHON_INSTALL_DIR="$(uv python dir)" \
    UV_CONFIG_FILE="$here/uv.toml" \
    OH_CANVAS_SAFE_BACKEND_PORT=$backend \
    OH_CANVAS_SAFE_AUTOMATION_PORT=$automation \
    OH_TELEMETRY_CONSENT=denied \
    node "$repo/bin/agent-canvas.mjs" --port $ingress >"$work/stack.log" 2>&1 &
launcher=$!

status() { curl -s -o /dev/null -m 5 -w '%{http_code}' "$1" 2>/dev/null; }
versions() { # versions installed in the uvx environment of the process on port $1
  local pid dir
  pid=$(lsof -ti tcp:"$1" -sTCP:LISTEN | head -1)
  dir=$(ps -o command= -p "$pid" 2>/dev/null | grep -o '/[^ ]*/archive-v0/[^/]*' | head -1)
  for package in opentelemetry_api fastapi; do
    ls -d "$dir"/lib/python*/site-packages/${package}-*.dist-info 2>/dev/null |
      sed "s/.*site-packages\///;s/.dist-info//" | head -1
  done | tr '\n' ' '
}

for _ in $(seq 1 300); do
  [ "$(status http://127.0.0.1:$backend/server_info)" != "000" ] &&
    [ "$(status http://127.0.0.1:$automation/api/automation/health)" != "000" ] && break
  kill -0 $launcher 2>/dev/null || break
  sleep 1
done
sleep 3
echo "agent-server GET /server_info           -> $(status http://127.0.0.1:$backend/server_info)  $(versions $backend)"
echo "automation   GET /api/automation/health -> $(status http://127.0.0.1:$automation/api/automation/health)  $(versions $automation)"
grep -h -m1 -o "TypeError: get_logger() takes[^\"]*" "$work/stack.log"
node "$here/shot.mjs" "$repo" "http://127.0.0.1:$ingress/" "$out"

kill -INT $launcher 2>/dev/null
for _ in $(seq 1 20); do kill -0 $launcher 2>/dev/null || break; sleep 1; done
for port in $ingress $backend $automation; do lsof -ti tcp:$port | xargs kill 2>/dev/null; done
rm -rf "$work"
