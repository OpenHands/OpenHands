# F11 — Provider connections

A provider connection is a named, shared credential (provider, API key,
optional base URL) that many LLM profiles link to instead of carrying their own
key. The connections manager that listed, edited, bulk-added from and deleted
connections lived on the LLM page, which now redirects to `/agents`; it is no
longer reachable. A user can still create a connection from the Model Router
editor's **Add connection** (inside the agent form's Model Router card, F12),
link an LLM profile to one in the LLM profile editor (`F10.connection-link`) and
run conversations on the linked profile. Editing, rotating and deleting a
connection have no UI (Known issue [#20493](https://github.com/OpenHands/OpenHands/issues/20493)).

Source: `src/components/features/settings/llm-profiles/provider-connections-manager.tsx`, `src/components/features/settings/llm-profiles/provider-connection-row.tsx`, `src/components/features/settings/llm-profiles/provider-connection-actions-menu.tsx`, `src/components/features/settings/llm-profiles/provider-connection-modal.tsx`, `src/components/features/settings/llm-profiles/delete-provider-connection-modal.tsx`, `src/components/features/settings/llm-profiles/llm-profiles-manager.tsx`, `src/api/provider-connections-service/`.

Server: F23.

## Sub-features

- `F11.create-validation`: in **Add provider connection** focus starts on Name; Save stays disabled until Name, a picked Provider and API Key are non-blank (whitespace does not count); a provider typed but not picked is cleared, or reverts to the provider picked before; Enter does not submit.
- `F11.provider-picker`: the Provider combobox lists `Verified Models` (OpenHands, Anthropic, OpenAI, …, deepseek, …) and `Other Models` groups and filters as you type.
- `F11.create`: Save creates the connection (toast `Connection "<name>" created`) and selects it in the router editor's **Create missing router LLM profiles using** picker; the key is stored but never shown.
- `F11.create-cancel`: Cancel, Escape and a backdrop click close the modal without creating anything; reopening starts empty.
- `F11.create-error`: a server rejection (for example a name over 128 characters) keeps the modal open and toasts a readable message.
- `F11.agent-uses-connection`: a conversation on a profile linked to the connection runs with the connection's key.
- `F11.phone`: at 390 px the modal fits without horizontal page overflow.

## How to get to it (user POV)

- Agent page (`/agents`) → **Add agent profile** or a row's **Edit** → **Model Router** card → **Add Model Router** → a template or **Custom** → **Add connection** (`meta-profile-add-provider-connection`, create editor only).
- `/settings/llm` redirects to `/agents`; the command menu has no connection command.
- Linking a profile to a connection: the LLM profile modal's **Provider connection** selector (`llm-provider-connection-input`, F10).

## Driving it with control-openhands

Preconditions:

- Baseline state (launched, doctored, `onboard --skip` done), `control-openhands llm preset deepseek` (the router editor needs saved LLM profiles), desktop viewport.
- A DeepSeek key in `DEEPSEEK_API_KEY` or a file. Pass it only with `browser fill ... --value-env DEEPSEEK_API_KEY` or `--value-file <key file>`; never on the command line.
- **Open the modal** means `control-openhands browser goto /agents`, `control-openhands browser click 'testid=add-agent-profile'`, `control-openhands browser click 'testid=agent-model-router-section >> summary'`, `control-openhands browser click 'testid=add-meta-profile'`, `control-openhands browser click 'testid=meta-profile-template-custom'` and `control-openhands browser click 'testid=meta-profile-add-provider-connection'` (`browser wait 'testid=provider-connection-modal'`). Its Save is `provider-connection-submit`; Cancel has no test id (`'role=dialog >> nth=-1 >> role=button[name="Cancel"]'`).
- Blocked here: Cloud (needs a Cloud account with an organization).

- **Validation and provider picker (`F11.create-validation`, `F11.provider-picker`).** **Open the modal**: `control-openhands browser text 'role=dialog >> nth=-1'` starts `Add provider connection` with Name, Provider, API Key and Base URL (Optional), and `browser eval "document.activeElement.dataset.testid"` is `provider-connection-name-input`. Fill only the name (`QA_deepseek`): `browser enabled 'testid=provider-connection-submit'` is `false`. `control-openhands browser click 'testid=provider-connection-provider-input'`: the list has `Verified Models` and `Other Models`, starting `OpenHands|Anthropic|OpenAI|Mistral AI|Gemini|deepseek` (`browser eval "[...document.querySelectorAll('[role=listbox] [role=option]')].slice(0,6).map(e=>e.innerText.trim().split('\\n')[0]).join('|')"`); `browser press Escape`.
- **Create (`F11.create`).** In that modal `control-openhands browser fill 'testid=provider-connection-provider-input' deepseek`, `control-openhands browser click 'role=option[name="deepseek"] >> nth=0'`, `control-openhands browser fill 'testid=provider-connection-api-key-input' --value-env DEEPSEEK_API_KEY`, `control-openhands browser screenshot --feature F11.create --name in-router-editor`, `control-openhands browser click 'testid=provider-connection-submit'` and `control-openhands browser wait-text 'Connection "QA_deepseek" created' --timeout 15000`. The modal closes and `control-openhands browser value 'testid=meta-profile-router-connection'` is `QA_deepseek (deepseek)`; `control-openhands api GET /api/llm/provider-connections` lists `QA_deepseek` / `deepseek` with no key in the body. Saving a router with that connection picked creates its missing table models as linked profiles (`F12.router-profiles`).
- **Cancel (`F11.create-cancel`).** **Open the modal**, fill the name `QA_unused`, click Cancel and `browser wait 'testid=provider-connection-modal' --state detached`: the router editor keeps its values and `api GET /api/llm/provider-connections` has no `QA_unused` (`F12.add-connection-cancel`).
- **Server error (`F11.create-error`).** **Open the modal**, fill a 130-character name (`"QA_$(printf 'x%.0s' $(seq 1 127))"`), pick deepseek, fill the key `dummy-key-3` and click `testid=provider-connection-submit`: the modal stays open (`browser count 'testid=provider-connection-modal'` is `1`) and `browser toasts` reads `String should have at most 128 characters`.
- **The agent uses the connection's key (`F11.agent-uses-connection`).** Link an LLM profile to `QA_deepseek` (`F10.connection-link`: Edit it in an agent form's LLM card, choose `QA_deepseek` in `llm-provider-connection-input`, Save), switch only that profile on in an agent profile, set the agent active and run `control-openhands conversation start --prompt "Reply with only the word pong. Do not run any tools." --wait --timeout 240`: the model is `deepseek/deepseek-flash` and the agent replies `pong` (screenshot `--feature F11.agent-uses-connection --name pong` on the conversation).
- **Phone layout (`F11.phone`).** `control-openhands browser viewport phone`, **Open the modal** (scroll to `meta-profile-add-provider-connection` first) and `control-openhands browser bbox 'role=dialog >> nth=-1'`: x 20, 351 px wide, `insideViewport` `true`, `pageHorizontalOverflow` `false` (screenshot `--feature F11.phone --name connection-modal-phone`). Cancel and `browser viewport desktop`.
- **Cleanup.** No UI deletes a connection: delete the linked profiles first (F10), then `control-openhands api DELETE /api/llm/provider-connections/<id> --write` with the id from `api GET /api/llm/provider-connections`.

## Gotchas

- Select the Provider by clicking an option (`testid=provider-item-<name>` exists only for verified providers; use `'role=option[name="<label>"]'` for the others), or with `browser choose 'testid=provider-connection-provider-input' <label>`. `browser fill` alone types a filter that is cleared on blur and leaves Save disabled.
- `browser fill ... --value-file <key file>` needs no positional value and prints only the length; keep keys out of commands and screenshots (the field is a password input).
- `role=dialog` matches two nested elements in these modals; count `> 0`, do not expect `1`.
- The first profile added on a run with no profiles becomes the active one. Activating a linked profile copies the resolved key into the active agent settings, which keep the connection id: that is why the server still counts a reference after every linked profile is gone ([OpenHands/software-agent-sdk#5498](https://github.com/OpenHands/software-agent-sdk/issues/5498)).
- Model Router's **Add connection** reuses this modal (F12); its toasts and fields are the same.
- Known issue [OpenHands/software-agent-sdk#5497](https://github.com/OpenHands/software-agent-sdk/issues/5497): after a key rotation, new conversations still run agent steps on the old key; only title generation uses the new one (rotation is API-only now).
- Known issue [OpenHands/software-agent-sdk#5207](https://github.com/OpenHands/software-agent-sdk/issues/5207): OpenRouter linked profiles can lose connection credentials at raw agent/condenser startup or reuse stale credentials after rotation; opaque reasoning can also be lost on persisted turns. End-to-end checks need an approved OpenRouter connection and a model returning reasoning_details, including the linked-profile switch and reload path; loopback failure does not prove them. (`F11.agent-uses-connection`).
