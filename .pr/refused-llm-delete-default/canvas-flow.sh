#!/usr/bin/env bash
# Repro for #20742 with verify-openhands' control-openhands: Canvas built from
# this checkout plus the agent-server it pins, on a fresh private state dir.
# Both asserts pass with the fix; on main they fail with the values the bug
# produces, which the tool marks in bugChecks.
# Usage, from the repo root: bash .pr/refused-llm-delete-default/canvas-flow.sh <label>
set -uo pipefail
label=${1:-run}
out=$(cd "$(dirname "$0")" && pwd)
C=.agents/skills/verify-openhands/scripts/control-openhands

run=$($C launch --new --print-run --build always ${MIN_FREE_MB:+--min-free-mb $MIN_FREE_MB}) || { echo "$run"; exit 3; }
export OH_VERIFY_RUN=$run
trap '$C stop >/dev/null' EXIT
$C onboard --skip >/dev/null

# Arrange: LLM profiles A (active) and B.
for n in A B; do
  $C api POST "/api/profiles/$n" --write \
    --data '{"llm":{"model":"openai/gpt-4o-mini","api_key":"sk-dummy"}}' >/dev/null
done
$C api POST /api/profiles/A/activate --write >/dev/null

# Agents: Save `default` once (it now lists ["A"]), then add `reviewer` (on A).
$C browser goto /agents >/dev/null
$C browser click '[data-testid=agent-profile-row]:has([title="default"]) >> testid=agent-profile-edit' >/dev/null
$C browser wait 'testid=save-agent-profile-btn' >/dev/null
$C browser click 'testid=save-agent-profile-btn' >/dev/null
$C browser click 'testid=add-agent-profile' >/dev/null
$C browser fill 'testid=agent-profile-name-input' reviewer >/dev/null
$C browser click 'testid=save-agent-profile-btn' >/dev/null
$C browser wait-text 'Profile "reviewer" created' --timeout 10000 >/dev/null

# Edit `default` -> LLM card -> delete A. The server refuses: reviewer uses A.
$C browser goto /agents >/dev/null
$C browser click '[data-testid=agent-profile-row]:has([title="default"]) >> testid=agent-profile-edit' >/dev/null
$C browser click 'testid=agent-profile-llm-choices-delete-A' >/dev/null
$C browser click 'testid=delete-profile-confirm' >/dev/null
$C browser wait-text 'referenced by 1 agent profile(s): reviewer' --timeout 10000 >/dev/null

rc=0
$C assert --field body.profile.llm_profile_ref --equals A --bug-shows B \
  -- api GET /api/agent-profiles/default || rc=1

# New chat from Home.
$C browser goto / >/dev/null
$C browser wait 'testid=chat-input' >/dev/null
$C conversation start --prompt 'say hi' --timeout 30 >/dev/null 2>&1
path=$($C browser screenshot --feature refused-llm-delete --name "$label-home" | grep -o '"path": *"[^"]*"' | cut -d'"' -f4)
cp "$path" "$out/$label-home-new-chat.png"
$C assert --field count --equals 1 --bug-shows 0 -- conversation list || rc=1
exit $rc
