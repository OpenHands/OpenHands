#!/usr/bin/env bash
# Serve the local Agent Canvas build with the per-provider upload limits from
# the feature branch, instead of the bundle baked into the container image.
#
# The installed /opt/agent-canvas/static-server.mjs predates the
# --provider-upload-limits flag, so the overlay runs the copy from this
# checkout against a locally built frontend. Everything else (port, base path,
# upstream routes) is taken from the running instance, so the app behaves the
# same way the container-served one does.
#
# Usage:
#   scripts/dev-with-provider-limits-overlay.sh [--limits '{"anthropic":10}']
#
# The --limits JSON is injected as
# window.__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__ and overrides the compiled-in
# per-provider image limits for the listed providers.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALLED_DIR="${AGENT_CANVAS_INSTALLED_DIR:-/opt/agent-canvas}"
# Match only the static server, not the agent server (whose command line
# mentions the port too when it is inspected loosely).
RUNNING_PID="$(pgrep -f "static-server\.mjs .*--port ${PORT:-8000}" | head -1 || true)"

LIMITS='{"anthropic":10}'
while [ $# -gt 0 ]; do
  case "$1" in
    --limits)
      LIMITS="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ -z "$RUNNING_PID" ]; then
  echo "Could not find the running static server to mirror." >&2
  exit 1
fi

# Reuse the exact arguments of the running instance so the overlay is a
# drop-in replacement, with the served directory swapped for the local build.
mapfile -t ARGS < <(tr '\0' '\n' < "/proc/$RUNNING_PID/cmdline" | tail -n +2)

# The first element is the installed server's path, not a flag. Drop it and
# use this checkout's copy instead, which understands --provider-upload-limits.
ARGS=("${ARGS[@]:1}")

for i in "${!ARGS[@]}"; do
  if [ "${ARGS[$i]}" = "--dir" ]; then
    ARGS[$((i + 1))]="$REPO_ROOT/build"
  fi
done

# The session key is passed through the environment, never on the command line.
SESSION_API_KEY="$(tr '\0' '\n' < "/proc/$RUNNING_PID/environ" |
  sed -n 's/^SESSION_API_KEY=//p')"

echo "Overlaying the local build at $REPO_ROOT/build"
echo "Provider upload limits: $LIMITS"
echo "Stopping the installed static server (pid $RUNNING_PID)"

kill "$RUNNING_PID"
for _ in $(seq 1 20); do
  kill -0 "$RUNNING_PID" 2>/dev/null || break
  sleep 0.5
done

cd "$REPO_ROOT"
SESSION_API_KEY="$SESSION_API_KEY" \
  node scripts/static-server.mjs \
  "${ARGS[@]}" \
  --provider-upload-limits "$LIMITS" &
OVERLAY_PID=$!

sleep 2
if kill -0 "$OVERLAY_PID" 2>/dev/null; then
  echo "Overlay static server running (pid $OVERLAY_PID)"
else
  echo "Overlay static server failed to start." >&2
  exit 1
fi

echo "Open http://127.0.0.1:8000/canvas/settings/llm"
echo "Press Ctrl-C to stop."
wait "$OVERLAY_PID"
