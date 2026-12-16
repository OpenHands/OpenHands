#!/usr/bin/env bash
# #20743, the path the fix touches, with verify-openhands' control-openhands:
# Canvas built from this checkout plus the agent-server it pins, on a fresh
# private state dir. Renames `my-agent`, switches on LLM `B` and saves; the
# assert checks both edits landed. control-openhands cannot fail one request,
# so the failed-save case is covered by the component test in this PR.
# Usage, from the repo root: bash .pr/agent-editor-rename-failed-save/canvas-flow.sh <label>
set -uo pipefail
label=${1:-run}
out=$(cd "$(dirname "$0")" && pwd)
C=.agents/skills/verify-openhands/scripts/control-openhands

run=$($C launch --new --print-run --build always ${MIN_FREE_MB:+--min-free-mb $MIN_FREE_MB}) || { echo "$run"; exit 3; }
export OH_VERIFY_RUN=$run
trap '$C stop >/dev/null' EXIT
$C onboard --skip >/dev/null

# Arrange: LLM profiles A (active) and B; `my-agent` allows only A.
for n in A B; do
  $C api POST "/api/profiles/$n" --write \
    --data '{"llm":{"model":"openai/gpt-4o-mini","api_key":"sk-dummy"}}' >/dev/null
done
$C api POST /api/profiles/A/activate --write >/dev/null
$C api POST /api/agent-profiles/my-agent --write \
  --data '{"agent_kind":"openhands","llm_profile_ref":"A","available_llm_profile_refs":["A"]}' >/dev/null

# Agents: edit `my-agent`, rename it, switch on B, Save.
$C browser goto /agents >/dev/null
$C browser click '[data-testid=agent-profile-row]:has([title="my-agent"]) >> testid=agent-profile-edit' >/dev/null
$C browser fill 'testid=agent-profile-name-input' my-agent-renamed >/dev/null
$C browser click 'testid=agent-profile-available-llm-B' --force >/dev/null
$C browser click 'testid=save-agent-profile-btn' >/dev/null
$C browser wait-text 'Profile "my-agent-renamed" updated' --timeout 10000 >/dev/null
path=$($C browser screenshot --feature rename-save --name "$label-list" | grep -o '"path": *"[^"]*"' | cut -d'"' -f4)
cp "$path" "$out/$label-agents-list.png"

$C assert --field body.profile.available_llm_profile_refs --equals '["A","B"]' \
  -- api GET /api/agent-profiles/my-agent-renamed
