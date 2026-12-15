#!/usr/bin/env bash
# #20743 in the running app: Canvas built from this checkout + agent-server
# 1.71.1 via verify-openhands' control-openhands, then screenshot.mjs renames
# `my-agent`, switches on LLM `B` and saves, with that save dropped once.
# Usage, from the repo root: bash .pr/agent-editor-rename-failed-save/canvas-flow.sh before|after
set -euo pipefail
label=$1
out=$(cd "$(dirname "$0")" && pwd)
C=.agents/skills/verify-openhands/scripts/control-openhands

export OH_VERIFY_RUN=$($C launch --new --print-run --build always ${MIN_FREE_MB:+--min-free-mb $MIN_FREE_MB})
trap '$C stop >/dev/null 2>&1' EXIT
$C onboard --skip >/dev/null

for n in A B; do
  $C api POST "/api/profiles/$n" --write \
    --data '{"llm":{"model":"openai/gpt-4o-mini","api_key":"sk-dummy"}}' >/dev/null
done
$C api POST /api/profiles/A/activate --write >/dev/null
$C api POST /api/agent-profiles/my-agent --write \
  --data '{"agent_kind":"openhands","llm_profile_ref":"A","available_llm_profile_refs":["A"]}' >/dev/null

$C browser goto /agents >/dev/null
$C browser wait '[data-testid=agent-profile-row]:has([title="my-agent"])' >/dev/null
$C browser stop >/dev/null
node "$out/screenshot.mjs" "$OH_VERIFY_RUN" "$label" "$out"
$C api GET /api/agent-profiles | python3 -c 'import json,sys; print("stored profiles:", sorted(p["name"] for p in json.load(sys.stdin)["body"]["profiles"]))'
