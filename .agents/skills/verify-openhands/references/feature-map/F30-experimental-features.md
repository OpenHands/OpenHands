# F30 — Experimental features and reactions

Settings → Experimental lists the features a user can turn on or off for
themselves. The list, labels and descriptions come from the Agent Server, and
a change applies to conversations started afterwards. A notice under the list
says experimental features can change and are not guaranteed to stay
backwards compatible. The page and its navigation entries exist only for local
backends; Cloud does not show them. Turning **Projects** on also turns on the
features Projects is built with that the server lists and that are off. The
agent can put an emoji reaction on the user's messages when its agent profile
includes the `react` tool, and the user can react to the agent's messages from
a small picker under each one. The agent sees the user's reactions on its next
turn. With **Conversation mentions** on, typing `#`
in the composer lists the user's other conversations and inserts a mention,
and mentions in messages open the conversation they name.

Source: `src/routes/experimental-settings.tsx`, `src/api/experimental-features-service/`, `src/api/conversation-reactions-service/`, `src/hooks/query/use-experimental-features.ts`, `src/hooks/mutation/use-update-experimental-feature.ts`, `src/components/features/chat/message-reactions.tsx`, `src/hooks/use-settings-nav-items.ts`.

Server: F18, F37.

## Sub-features

- `F30.open`: `/settings/experimental` shows the heading **Experimental**, one switch per server feature (`experimental-switch-<key>`) with its label and description, in the order `GET /api/settings/experimental` returns them, and the notice `Experimental features can change significantly and are not guaranteed to stay backwards compatible.` (`experimental-notice`) below the list.
- `F30.projects-turns-on`: switching **Projects** (`experimental-switch-projects`) on also switches on, at once, each of Decision cards (`ask_user`), Message edits (`message_edits`), Conversation reactions (`conversation_reactions`) and Conversation mentions (`conversation_mentions`) that the server lists and that is off: one `PATCH /api/settings/experimental/<key>` per such feature next to the one for `projects`, none for a feature already on or not listed. The switches show it after `browser reload`. Switching Projects off changes no other switch.
- `F30.toggle`: clicking a switch saves at once (no Save button): `GET /api/settings/experimental` reports the new `enabled` value, and the switch keeps it after `browser reload`. Expected: a switch that fails to save shows one error toast. Known failure (reproduced 2026-11-21, [#19933](https://github.com/OpenHands/OpenHands/issues/19933)): with the Agent Server stopped, one click returns `PATCH /api/settings/experimental/<key>` `502` and shows two toasts, `An error occurred` at once and `Could not change the feature. Please try again.` about 5 s later.
- `F30.agent-reacts`: with an active agent profile whose **Tools** (`Choose tools`) include `react`, a conversation started afterwards whose prompt asks the agent to react with 👀 shows a 👀 chip (`reaction-eyes`) under the user's message, and no tool card for the `react` call.
- `F30.user-reacts`: hovering the agent's last message shows **Add reaction** (`add-reaction`); picking 👍 in the picker (`reaction-picker-+1`) shows the chip at once, and `conversation events <id> --kinds ReactionEvent --from-start` lists a user `ReactionEvent`. The agent's next turn sees it: its reply mentions the 👍 (whether it takes a reaction as consent is the model's choice). Known failure (reproduced 2026-12-15, [#20731](https://github.com/OpenHands/OpenHands/issues/20731)): on Agent Server 1.71.1 hovering the agent's message shows no **Add reaction** (`add-reaction` count `0`) and Settings → Experimental lists no **Conversation reactions** switch to bring it back; a user reaction stored through `POST /api/conversations/<id>/reactions` still renders its chip (`reaction-+1`) after a reload.
- `F30.picker-placement`: the picker opens beside its button when it fits and above it when it does not (`reaction-picker` `data-placement` is `beside` or `above`); either way it stays inside the viewport, also at `browser viewport phone`. It needs the **Add reaction** button of the user-reacts row (#20731).
- `F30.conversation-mentions`: the list includes **Conversation mentions** (`experimental-switch-conversation_mentions`, `The agent can find your other conversations by title, read one you point it at, and link to them in its answers. Applies to conversations started after you turn it on.`). Its state applies at once in the browser, also to conversations started earlier: on, the composer's `#` list (F05.conversation-mention-picker) and mention links (F06.conversation-mention-link) work; off, `#` opens nothing and a mention reads as its plain title. What the agent does with mentions needs a model. Known failure (reproduced 2026-12-15, [#20697](https://github.com/OpenHands/OpenHands/issues/20697)): on Agent Server 1.71.1 `GET /api/settings/experimental` has no `conversation_mentions` entry and the page has no **Conversation mentions** switch, so the `#` list and mention links stay off.
- `F30.flag-off`: with `conversation_reactions` off, a new conversation shows no `add-reaction` button and the agent has no `react` tool. On Agent Server 1.71.1 the server lists no such switch (#20731); the `react` tool follows the agent profile's Tools, and the default profile's Standard tools have none.

## How to get to it (user POV)

- Sidebar settings gear (`backend-selector-settings-link`, which opens Application), then **Experimental**, the last of the five local settings links (`sidebar-settings-/settings/experimental`); on phones and tablets the last row of the `/settings` hub.
- Direct URL `/settings/experimental`.
- Command menu (`Control+k` or `Meta+k`): search "Experimental" and choose **Experimental**.
- Reactions: under the agent's messages in a conversation (the agent's own reactions need the `react` tool in the active agent profile's Tools, Settings → Agent, F13).

## Driving it with control-openhands

Preconditions:

- Baseline state and an LLM: `control-openhands llm preset deepseek --api-key-file <key file>`.
- Read the flags once: `control-openhands api GET /api/settings/experimental` (on Agent Server 1.71.1 the entries are, in order, `ask_user`, `message_edits`, `factories`, `projects`, `marketplace`, all off on a fresh run).

Bullets:

- **Open (`F30.open`).** `control-openhands browser goto /settings/experimental`, `control-openhands browser wait 'testid=experimental-switch-ask_user' --state attached`, `control-openhands browser text 'testid=experimental-settings-screen'` (lists every server feature's label and description), `control-openhands browser text 'testid=experimental-notice'`, `control-openhands browser screenshot --feature F30.open --name desktop`.
- **Toggle (`F30.toggle`).** With `message_edits` off (`control-openhands api GET /api/settings/experimental --pick body.1.enabled` is `false`), `control-openhands browser click 'testid=experimental-switch-message_edits' --force`; after a second, the same read is `true`. `control-openhands browser reload`, `control-openhands browser wait 'testid=experimental-switch-message_edits' --state attached` and `control-openhands browser eval "document.querySelector('[data-testid=experimental-switch-message_edits]').checked"` is `true`. Click it again to turn it off (`false`).
- **Projects turns on its features (`F30.projects-turns-on`).** With every switch off, `control-openhands browser network --clear`, `control-openhands browser click 'testid=experimental-switch-projects' --force`, wait 2 s: `control-openhands api GET /api/settings/experimental` has `projects`, `ask_user` and `message_edits` `true` and `factories`, `marketplace` `false`; `control-openhands browser network --filter experimental` lists exactly three `PATCH`es, `/api/settings/experimental/projects`, `/ask_user` and `/message_edits`, each `200`, and `browser toasts --history` is empty. `control-openhands browser reload`, then `control-openhands browser eval "[...document.querySelectorAll('[data-testid^=experimental-switch-]')].map(e=>e.dataset.testid.replace('experimental-switch-','')+'='+e.checked).join(' ')"` reads `ask_user=true message_edits=true factories=false projects=true marketplace=false` (`browser screenshot --feature F30.projects-turns-on --name desktop-on`). Click Projects again: only `projects` turns `false`. At `browser viewport phone`, reload, turn `ask_user` off (leave `message_edits` on), clear the network log and click Projects: the `PATCH`es are only `projects` and `ask_user`, and the page has no horizontal overflow (`browser bbox 'testid=experimental-settings-screen'`, `pageHorizontalOverflow` `false`). Restore: click `projects`, `ask_user` and `message_edits` off, and `browser viewport desktop`.
- **Agent reacts (`F30.agent-reacts`).** Arrange the tool through the UI (F13): `control-openhands browser goto /agents`, `control-openhands browser click 'testid=add-agent-profile'`, `control-openhands browser fill 'testid=agent-profile-name-input' QA_react`, `control-openhands browser click 'testid=agent-behavior-section >> summary'`, `control-openhands browser choose 'testid=agent-settings-tools-mode' 'Choose tools'`, `control-openhands browser click 'testid=agent-settings-tool-react >> xpath=ancestor::label'`, `control-openhands browser click 'role=button[name="Save"]'` (`Profile "QA_react" created`), then on its row `control-openhands browser click 'testid=agent-profile-row >> has-text=QA_react >> testid=agent-profile-menu-trigger'` and `control-openhands browser click 'testid=agent-profile-set-active'`. Then `control-openhands conversation start --prompt "React with the 👀 emoji on this message using your react tool. Then ask me one yes/no question: should you create the file qa-sync.txt containing the word approved? Do not create it yet; end your turn after asking." --wait --timeout 300`, then `control-openhands browser wait 'testid=agent-message'` and `control-openhands browser count 'testid=reaction-eyes'` (`1`); `control-openhands browser count 'testid=event-group'` is `1` (only `Initialized session`: the `react` call has no tool row), while `conversation events <id> --kinds ActionEvent,ReactionEvent --from-start` lists the `react` action and an agent `ReactionEvent`. After the user-reacts and picker bullets, set `default` active again and delete `QA_react` (F13).
- **User reacts (`F30.user-reacts`).** Expected as the sub-feature says; Known failure (reproduced 2026-12-15, [#20731](https://github.com/OpenHands/OpenHands/issues/20731)): the hover shows no `add-reaction`, so the click below times out.

  ```sh known-bug F30.user-reacts no-add-reaction
  qa_conversation=$(control-openhands conversation start --prompt 'Reply with exactly the word READY and nothing else. Do not run any tools.' --wait | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
  control-openhands browser viewport desktop
  control-openhands browser goto "/conversations/$qa_conversation"
  control-openhands browser wait 'testid=agent-message'
  control-openhands browser hover 'testid=user-message'
  control-openhands browser hover 'testid=agent-message >> nth=-1'
  control-openhands assert --field count --equals 1 -- browser count 'testid=agent-message >> nth=-1 >> role=button[name="Copy to clipboard"]'
  control-openhands browser screenshot --feature F30.user-reacts --name no-add-reaction
  control-openhands assert --field count --equals 1 --bug-shows 0 -- browser count 'testid=agent-message >> nth=-1 >> testid=add-reaction' # bug
  ```

  Then `control-openhands browser hover 'testid=agent-message >> nth=-1'`, `control-openhands browser click 'testid=agent-message >> nth=-1 >> testid=add-reaction' --force`, `control-openhands browser click 'testid=reaction-picker-+1'`, `control-openhands browser screenshot --feature F30.user-reacts --name reacted`. `control-openhands conversation events <id> --kinds ReactionEvent --from-start --full` lists an agent and a user `ReactionEvent`. `control-openhands conversation send <id> --prompt "Status?" --wait`: the agent's reply (`conversation events <id> --last 4 --full`) mentions the 👍 on its question.
- **Picker placement (`F30.picker-placement`).** `control-openhands browser viewport phone`, hover the last agent message and click `add-reaction` as above, then `control-openhands browser attr 'testid=reaction-picker' data-placement` (`beside` or `above`) and `control-openhands browser bbox 'testid=reaction-picker'` (`insideViewport` `true`). Press Escape and `control-openhands browser viewport desktop`.
- **Conversation mentions (`F30.conversation-mentions`).** `control-openhands browser text 'testid=experimental-settings-screen'` lists `Conversation mentions` with its description. Known failure (reproduced 2026-12-15, #20697): on Agent Server 1.71.1 the list is Decision cards, Message edits, Factories, Projects, Marketplace, and the switch below is missing. `control-openhands browser click 'testid=experimental-switch-conversation_mentions' --force`, then `control-openhands api GET /api/settings/experimental --pick body.2.enabled` is `true` and after `control-openhands browser reload` `control-openhands browser eval "document.querySelector('[data-testid=experimental-switch-conversation_mentions]').checked"` is `true`. Then run the F05.conversation-mention-picker and F06.conversation-mention-link bullets; a mention sent while the switch was off becomes a link once it is on, without starting a new conversation.
- **Failed switch (`F30.toggle`, #19933).** On `/settings/experimental`, `control-openhands browser toasts --history --clear`, `control-openhands service stop agent-server`, `control-openhands browser click 'testid=experimental-switch-message_edits' --force`, wait 10 s, `control-openhands browser toasts --history` and `control-openhands browser network --filter experimental` (`PATCH` `502`); the page then shows `Could not load experimental features from the agent server.` Bring the server back with `control-openhands restart`.
- **Flag off (`F30.flag-off`).** Needs a server that lists `conversation_reactions` (not Agent Server 1.71.1, #20731). Turn the switch off as in the toggle bullet, start a new conversation with any prompt, and `control-openhands browser count 'testid=add-reaction'` is `0`. Turn it back on afterwards.

## Gotchas

- A flag change applies to conversations started afterwards; a conversation started while the flag was on keeps its `react` tool after the flag is turned off.
- The switch is a visually hidden checkbox: click it with `--force`, and read the state from the API rather than the DOM.
- The add-reaction button appears on hover: hover the message first, or click with `--force`.
- Cloud backends never show this page or its navigation entries; driving them needs a Cloud account and is blocked here.
