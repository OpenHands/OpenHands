#!/usr/bin/env bash
# The #20742 steps in the running app, driven by verify-openhands'
# control-openhands on a fresh private state dir. Writes <label>-*.png here.
# Usage, from the repo root: bash .pr/refused-llm-delete-default/canvas-flow.sh before|after
set -euo pipefail
label=$1
out=$(cd "$(dirname "$0")" && pwd)
C=.agents/skills/verify-openhands/scripts/control-openhands

export OH_VERIFY_RUN=$($C launch --new --print-run --build always)
trap '$C stop >/dev/null 2>&1' EXIT
$C onboard --skip >/dev/null

shot() {
  local path
  path=$($C browser screenshot --feature refused-llm-delete --name "$label-$1" | grep -o '"path": *"[^"]*"' | head -1 | cut -d'"' -f4)
  cp "$path" "$out/$label-$1.png"
}
refs() {
  $C api GET /api/agent-profiles/default | python3 -c 'import json,sys; p=json.load(sys.stdin)["body"]["profile"]; print("default:", p["llm_profile_ref"], p["available_llm_profile_refs"])'
}
toasts() {
  $C browser toasts --history | python3 -c 'import json,sys; print("toasts:", [t["text"] for t in json.load(sys.stdin).get("history", [])])'
}

# Two LLM profiles, A active.
for n in A B; do
  $C api POST "/api/profiles/$n" --write \
    --data '{"llm":{"model":"openai/gpt-4o-mini","api_key":"sk-dummy"}}' >/dev/null
done
$C api POST /api/profiles/A/activate --write >/dev/null

# Agents: Save `default` once, then add `reviewer` (starts on A).
$C browser goto /agents >/dev/null
$C browser wait 'testid=agent-profile-row' >/dev/null
$C browser click '[data-testid=agent-profile-row]:has([title="default"]) >> testid=agent-profile-edit' >/dev/null
$C browser wait 'testid=save-agent-profile-btn' >/dev/null
sleep 2
$C browser click 'testid=save-agent-profile-btn' >/dev/null
$C browser wait 'testid=add-agent-profile' >/dev/null
$C browser click 'testid=add-agent-profile' >/dev/null
$C browser fill 'testid=agent-profile-name-input' reviewer >/dev/null
sleep 1
$C browser click 'testid=save-agent-profile-btn' >/dev/null
$C browser wait-text 'Profile "reviewer" created' --timeout 10000 >/dev/null
refs

# Edit `default` -> LLM card -> delete A (refused: reviewer uses it).
$C browser goto /agents >/dev/null
$C browser wait 'testid=agent-profile-row' >/dev/null
$C browser click '[data-testid=agent-profile-row]:has([title="default"]) >> testid=agent-profile-edit' >/dev/null
$C browser wait 'testid=agent-profile-llm-choices-delete-A' >/dev/null
$C browser toasts --clear >/dev/null
$C browser click 'testid=agent-profile-llm-choices-delete-A' >/dev/null
$C browser click 'testid=delete-profile-confirm' >/dev/null
sleep 3
toasts
refs

# New chat from Home.
$C browser goto / >/dev/null
$C browser wait 'testid=chat-input' >/dev/null
$C browser toasts --clear >/dev/null
$C conversation start --prompt 'say hi' --timeout 30 >/dev/null 2>&1 || true
sleep 1
shot home-new-chat
toasts
echo "conversations: $($C conversation list | grep -c '"id"' || true)"
