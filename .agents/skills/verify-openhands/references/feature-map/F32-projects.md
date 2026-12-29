# F32 — Projects (default view)

A project groups the conversations that work toward one goal. The Agent Server
stores it ([software-agent-sdk#6602](https://github.com/OpenHands/software-agent-sdk/pull/6602)):
the record, a `project` tag on each member, a coordinator conversation that
starts workers, and project files. Canvas shows what the server stores: the
projects in the sidebar, a project page with the coordinator, a board grouped by what
needs the user, the files and the project's memory. Inside a project (its page
or one of its conversations) the sidebar lists the project's conversations
instead of all conversations, and a member conversation gets a **Project** tab
beside the chat with the project's files and pull requests. A conversation
outside any project can become one in a step (**Turn into project** in its
menus and the command menu, or **Start from a conversation** in New project):
the new coordinator is told to read it first, and the conversation itself
stays outside. Everything sits behind the `projects` experimental feature
(Settings › Experimental).

Source: `src/routes/project.tsx`, `src/routes/project-tab.tsx`, `src/hooks/query/use-conversation-project.ts`, `src/hooks/mutation/use-attach-project-file.ts`, `src/hooks/query/use-pull-request-status.ts`, `src/api/git-service/pull-request-status.api.ts`, `src/utils/project-board-group.ts`, `src/utils/pull-request-attention.ts`, `src/utils/user-activity.ts`, `src/components/features/projects/`, `src/api/projects-service/projects-service.api.ts`, `src/hooks/query/use-projects.ts`, `src/hooks/query/use-project-names.ts`, `src/components/features/conversation/project-badge.tsx`, `src/components/features/chat/project-message-header-line.tsx`, `src/utils/project-message-header.ts`, `src/components/features/sidebar/sidebar-rail-body.tsx`, `src/components/features/sidebar/sidebar-projects.tsx`, `src/stores/projects-nav-store.ts`, `src/components/features/sidebar/sidebar-nav-link.tsx`, `src/components/features/chat/chat-add-file-button.tsx`, `src/utils/project-artifact-kind.ts`, `src/hooks/mutation/use-turn-into-project.ts`.

## Sub-features

- `F32.off`: with `projects` off (or an Agent Server without Projects), the rail has no Projects row or section, conversation cards and headers show no project badge, a conversation tagged `project=<hex>` gets no project sidebar, Project tab or **Project file** item, and `/projects/<id>` says `Projects is turned off on this Agent Server. Turn it on in Settings › Experimental.` with a link to `/settings/experimental`, without calling `/api/projects`.
- `F32.entry`: switching **Projects** on in Settings › Experimental also switches on the related experimental features the server lists and that are off (Conversation reactions, Decision cards, Conversation mentions, Message edits; Agent Server 1.73.1 lists only Decision cards and Message edits); switching it off changes nothing else. With `projects` on and no projects, the rail shows a **Projects** row that is a button, not a link: it opens New project where you are. Once a project exists the row is gone from the nav and a **Projects** section follows it (outside a project view), with a fold toggle and an always-visible **+** for New project; in the collapsed rail the Projects icon opens a popover with the same list. `/projects` is no longer a page.
- `F32.create`: New project takes a name, goal, optional worker agent profile and the coordinator's workspace; the worker select defaults to `Project default (project-worker)` and lists the agent profiles except ACP agents and Projects' own `project-coordinator` and `project-worker` (the server makes `project-coordinator` with the first project); Create sends one `POST /api/projects` with `coordinator`, and the server's new coordinator conversation exists, idle, tagged `project=<id hex>`. At phone width the dialog fits the viewport: at 390 px it is 351 px wide at x 19.5 (`browser bbox 'testid=new-project-modal'` `insideViewport` `true`, no page overflow), and so is Edit's `edit-project-modal`; at 320×700 (`browser viewport narrow`) both stay inside the viewport: New project is 288×700 at y 0 with its heading at the top, and its form scrolls inside the dialog to reach Create.
- `F32.browse-folder`: New project's **Browse server folders** (under the Coordinator's workspace select) swaps the form for the server folder browser titled `Browse server folders`, whose confirm button reads **Use this folder**; Cancel, Escape and a backdrop click return to the form with the name, goal, worker profile and picked source conversation kept. **Use this folder** selects that folder's absolute path in the workspace select as an extra option (its text and `title` are the full path, so a long path is cut off at the select's right edge), replacing a source conversation's folder; choosing another option drops the extra option, and cancelling the dialog forgets it (reopened, New project lists only the registered workspaces). Create sends the path as the coordinator's `working_dir`; the folder is not registered as a workspace. A folder the server cannot list shows the error in the browser (`HTTP request failed (404 Not Found): {"detail":"Directory not found"}` for a folder deleted under it) and disables **Use this folder** until you move to a listable folder. Phone and 320 px widths keep the browser and form inside the viewport.
- `F32.isolated-workspace`: on an Agent Server whose conversations run only in Docker (`/server_info` `conversation_runtime` `docker` without `local` in `available_conversation_runtimes`), New project's workspace select offers only **A new folder** and is disabled, **Browse server folders** is disabled, and the dialog says `This backend uses isolated workspaces. Host folders and projects cannot be attached.`; Create still makes the project, its coordinator's `working_dir` is `/workspace`.
- `F32.start-from-conversation`: New project's optional **Start from a conversation** searches the latest conversations that are outside any project, not archived and not already turned into a project that still exists (`No conversation outside a project matches` otherwise); picking one fills an empty name with its title and the coordinator's workspace with its folder, and clearing it takes back only that folder. Create then does what Turn into project does, with the dialog's name and goal, and lands on the coordinator.
- `F32.list`: the sidebar's Projects section lists the backend's projects, those with a conversation that needs the user first (a count badge, `N need you`), then by latest activity; a project with a working conversation reads `Working` (the state yields to the ⋮ on hover). Five show, then **Show all N** / **Show fewer**. Clicking a name opens its coordinator conversation (the project page if it has none); right-click or the row's ⋮ offers **Board** (the project page), **Rename** (Edit) and **Delete project** (straight to the delete confirmation); from the ⋮ the menu opens beside it (from a right-click, at the pointer), inside the viewport (desktop and the phone drawer). On desktop widths the project page keeps a 40 px inset from the app sidebar (content never touches it).
- `F32.edit`: the pencil beside the project name (`project-edit`) opens Edit with the name and goal filled in; Save renames the project on the page and on the server. **Delete project** (`edit-project-delete`) asks `Delete "<name>"? Its files and memory are deleted. Its conversations are kept.`; confirming opens the last page you were on outside a project (Home if none), the sidebar no longer lists it, and its conversations remain (the coordinator loses its project tag).
- `F32.coordinator`: the project page's **Talk to the coordinator** opens the coordinator in the normal chat view; a message sent there reaches it like any conversation. While `projects` is on, no message of a project conversation (coordinator or worker) offers **Branch from here**; Copy stays. With two or more LLM profiles the coordinator runs on the model router, and Usage › **Compact context** in it is expected to condense. Known failure (reproduced 2026-12-13, [#20618](https://github.com/OpenHands/OpenHands/issues/20618)): it fails with the toast `Summarization LLM call failed: litellm.BadRequestError: LLM Provider NOT provided … You passed model=router`.
- `F32.board`: the conversations the coordinator starts appear on the board without a reload, grouped Needs you (attention needs_you + asking), Working, Idle, Resolved; a card that stopped on a question shows that question. Each conversation's state line (board and sidebar) reads what it needs from the user or where it stands: `Asked you a question`, `Resolved` for a resolved one on the board (a sidebar row resolved automatically shows only its reason, `Resolved automatically: …`), otherwise `Idle` once its turn is over (alongside the approval, error, stuck, paused and working states). A worker that resolves itself when it finishes (`resolved=auto`) moves to Resolved (it may show in Idle briefly first) with `Resolved automatically: <why>` on its card. Known failure (reproduced 2026-12-13, [#20618](https://github.com/OpenHands/OpenHands/issues/20618)): with two or more LLM profiles (coordinator on the model router), the Agent Server's resolution judge fails with `model=router` (`stack.log`: `Resolution judge failed for conversation <id>: LLMBadRequestError`), so a worker that just replied `done` lands in **Needs you** as `Asks: done` (5 of 6 workers).
- `F32.resolve`: Resolve sets `resolved=user` and keeps the other tags; Reopen removes `resolved` (and an automatic resolve's `resolvenote`); the card moves groups both ways.
- `F32.membership`: only the coordinator adds conversations (the project page has no New conversation button or Add a conversation picker); **Remove** asks `Remove "<title>" from this project? The conversation itself is kept.`, then drops the member's `project` tag (with the board's `turn` and `resolved` tags) and takes its card off the board; the coordinator cannot be removed.
- `F32.files`: Upload adds a file marked "Added by you"; a file a conversation saved reads `Saved by <conversation title>` with a link to that conversation; clicking a text file shows its contents, an image or PDF shows inline, other files say there is no preview; Download saves the file; Delete asks first, then removes it.
- `F32.attach`: in a member conversation, the composer's **+** menu offers **Add Project File** (last, after **Add Files and Images**), which picks one of the project's files and attaches it to the message; it is absent outside a project or with `projects` off.
- `F32.badge`: a member conversation's header shows the project's name as a link to its project page. At phone width the header still shows the conversation's title and its ⋮ menu can be tapped, without overlapping Git actions. Known failure (reproduced 2026-12-10, [#20448](https://github.com/OpenHands/OpenHands/issues/20448)): at 390 px the title is squeezed out: with the 6-character project `QA F32` the badge is 72 px and `conversation-name-title` 8 px wide (one letter shows); a longer name (up to 192 px of badge) leaves it 0 px and pushes the ⋮ under `conversation-git-actions-toggle`.
- `F32.memory`: the project page's **Memory · N** lists `MEMORY.md` and the topic files the project's conversations wrote (`update_project_memory`), with their age; clicking one shows its text below the list. With none it says `Nothing remembered yet. The project's conversations write here what later ones should know.`
- `F32.sidebar`: on a project's page and in its conversations the sidebar shows **Back** (to the last page you were on outside the project, Home if none), `PROJECT` and the project's name (a link to the project page, plain text on the page itself), the coordinator pinned on top as `Coordinator agent`, then the board's groups with each conversation's state, age and saved-file count (`1 file`). Resolved starts folded unless the open conversation is in it; the open conversation's row is highlighted and marked `aria-current="page"` (its state line reads as on any other row). Outside a project the normal conversation list and the Projects section return. The phone drawer shows the same list. From the `md` breakpoint (768 px) up, with the sidebar expanded or collapsed (the collapsed rail keeps a chevron named **Back**), the project page has no Back link of its own above the title; below it (phone) the sidebar is hidden and the page shows **Back** above the title, to the same place.
- `F32.project-tab`: a member conversation's right panel has a **Project** tab first. **Files · N** groups the project's files into From agents and From you, each with its source and age; clicking one previews it in place, **Attach** adds it to the composer, and **Upload file** adds a file to the project (download and delete stay on the project page). **PRs** lists the pull requests the project's conversations opened, or `No pull requests yet. When a conversation in this project opens one, it shows here.` At phone width the tab is on the `/conversations/<id>/panel` page.
- `F32.headers`: in the coordinator, the server's `[Update from …]`, `[Sent by …]`, `[Reply in …]`, `[Message from the user in …]` and `[Paused by the user: …]` header lines render as one compact line with a working mention; the user's own bracketed text is untouched.
- `F32.turn-into-project`: for a conversation outside any project (not archived), the header ⋮ menu, the sidebar row ⋮ menu and the command menu (Ctrl+K, `Start a project from this conversation`) offer **Turn into project**. One click shows `Starting project…`, creates a project named after the conversation whose coordinator shares the conversation's folder, sends the coordinator `[System: the user started this project from the conversation <mention>.] Read that conversation with read_conversation. …`, and opens the coordinator. The conversation stays outside the project with a hidden `turnedintoproject=<id>` tag (no chip, not in Edit tags); while that project exists the three places read **Open project** and open it; once it is deleted they read Turn into project again. Conversations in a project have neither item.
- `F32.load-error-retry`: when the Agent Server stops answering on an open project page, the board says `Couldn't load the project's conversations.` with **Retry** (keeping the last board under it), and a project page that cannot load the project says `Couldn't load projects.` with **Retry** instead of `Loading…`; Retry once the server is back loads the page.

## How to get to it (user POV)

- Turn on **Settings › Experimental › Projects**, or
  `control-openhands api PATCH /api/settings/experimental/projects --data '{"enabled": true}'`.
- Rail **Projects** (`sidebar-projects-button`) with no projects, or the
  Projects section's **+** (`sidebar-new-project`), opens New project, whose
  **Start from a conversation** field starts it from an existing conversation
  and whose **Browse server folders** picks the coordinator's folder on the
  server.
- The Projects section (`sidebar-projects`) lists the projects
  (`sidebar-project`); a name opens the coordinator, right-click or ⋮
  (`sidebar-project-more`) gives Board, Rename and Delete project.
- **Turn into project** / **Open project** in a conversation's header ⋮ menu
  (`conversation-name` › `ellipsis-button`), its sidebar row ⋮ menu (hover the
  row; the phone drawer has the same) and the command menu (Ctrl+K, type
  `project`), all `turn-into-project-button` in the menus.
- A project page is `/projects/<project id hex>`; the badge in a member
  conversation's header (`conversation-project-badge`) leads there too.

## Driving it with control-openhands

Preconditions:

- **Recipes describe expected behavior.** Record actual results in the run's
  ledger; unexecuted branches stay `not-run`.
- A local stack whose Agent Server serves Projects (`POST /api/projects`
  with `coordinator`) and meets the UI's minimum Agent Server version:
  `control-openhands api GET /api/settings/experimental` must list the key
  `projects`. The pinned Agent Server (1.73.1) lists it, so a default
  `control-openhands launch --new` runs every F32 recipe. On an Agent Server
  that does not list it, only `F32.off` can run; record the rest `blocked`.
- Canvas reads the flag through `@openhands/typescript-client`'s
  `listExperimentalFeatures`. A client without it reads every flag as off, so
  F32 shows nothing; record the client version with the run.
- `control-openhands llm preset deepseek` (or another authorized LLM) for
  `F32.board`, `F32.headers` and the coordinator branches; the REST-only
  branches need no model execution. Creating a project starts an idle coordinator
  and requires a saved LLM profile that its agent profile can resolve.
- Paper theme: `control-openhands browser eval "localStorage.setItem('openhands-color-theme','paper')"` and reload.

- **Off (`F32.off`).** With `projects` off,
  `control-openhands browser goto /conversations` and
  `control-openhands browser count 'testid=sidebar-projects-button'` and
  `browser count 'testid=sidebar-projects'` → 0.
  `control-openhands browser goto /projects/<any hex>`: `testid=projects-off`
  is visible and links to `/settings/experimental`. A conversation tagged
  `project=<hex>` shows no project chip on its card and no
  `testid=conversation-project-badge` in its header.

- **Entry and create (`F32.entry`, `F32.create`, `F32.list`).** Turn
  `projects` on (`control-openhands browser click 'testid=experimental-switch-projects' --force`
  on `/settings/experimental`) and reload. Turning Projects on also turns on
  the related switches the server lists that are off: with Agent Server 1.73.1
  `browser network --filter experimental` shows `PATCH` `projects`, `ask_user`
  and `message_edits` (each `200`), and
  `browser eval "[...document.querySelectorAll('[data-testid^=experimental-switch-]')].map(e=>e.dataset.testid.replace('experimental-switch-','')+':'+e.checked).join(' ')"`
  reads `ask_user:true message_edits:true factories:false factory_dashboards:false projects:true marketplace:false`
  (screenshot `--feature F32.entry --name projects-on-related-switches`). Before creating anything the rail
  shows `testid=sidebar-projects-button` and no `testid=sidebar-projects`;
  `browser goto /conversations`, click the button: `testid=new-project-modal`
  opens and the URL stays `/conversations`. Fill
  `testid=new-project-name` (`QA F32`), `testid=new-project-goal`, leave the
  worker profile on the default, pick the workspace, click
  `testid=new-project-create`. The URL becomes
  `/conversations/<coordinator>`; `control-openhands api GET /api/projects`
  has QA F32 with that `coordinator_conversation_id`, and the conversation is
  idle with tag `project=<id>` and no user message. Click
  `testid=sidebar-projects-back`: the rail now has no Projects button, and
  `testid=sidebar-projects` lists QA F32 (`testid=sidebar-project-link`,
  leading to the coordinator). For the second project, arrange a folder with
  `control-openhands fixture folder --name qa-project-workspace` and
  `control-openhands workspace open qa-project-workspace`. Go to
  `/conversations` and click the sidebar **+** (`testid=sidebar-new-project`).
  Fill the name and goal. Run `browser select 'testid=new-project-worker-profile' default`
  to select the named OpenHands agent profile, and
  `browser select 'testid=new-project-workspace' qa-project-workspace`.
  Create it and find its project ID in `api GET /api/projects` by matching
  the new coordinator URL to `coordinator_conversation_id`. Compare the selected
  profile UUID with `api GET /api/projects/<id> --pick worker_agent_profile_id`
  (ignore UUID hyphens) and `api GET /api/conversations/<coordinator id> --pick workspace.working_dir`
  with the fixture folder. Click `testid=sidebar-projects-back` again;
  the second project lists above the first.
  Right-click a row (`browser click 'testid=sidebar-project >> nth=0' --button right`,
  or hover and click `testid=sidebar-project-more`): `testid=sidebar-project-board`
  opens `/projects/<id>`, `testid=sidebar-project-rename` opens Edit and
  `testid=sidebar-project-delete` opens the delete confirmation directly
  (Cancel closes it). With six or more projects `testid=sidebar-projects-show-all`
  reads `Show all N`, then `Show fewer`. `testid=sidebar-projects-toggle` folds
  the section, and the fold survives a reload. In the collapsed rail
  `testid=sidebar-projects-button` opens `testid=sidebar-projects-popover`.
  The inset: on `/projects/<id>` at `browser viewport 1100x900`,
  `control-openhands browser eval "(()=>{const m=document.querySelector('[data-testid=project-page] main');return [getComputedStyle(m).paddingLeft,document.querySelector('aside').getBoundingClientRect().right,m.firstElementChild.getBoundingClientRect().left]})()"`
  is `["40px",300,340]` (`browser screenshot --feature F32.list --name inset-1100`).
  At `browser viewport phone`, open New project from the sidebar drawer:
  `browser bbox 'testid=new-project-modal'` has `x` 19.5, `width` 351,
  `insideViewport` `true` and `pageHorizontalOverflow` `false`; fill the name
  and goal and Create makes another project (`--feature F32.create --name
  phone-new-dialog`). The worker profile select
  (`testid=new-project-worker-profile`) offers `Project default (project-worker)`
  (the default) and each agent profile, but never `project-coordinator` or
  `project-worker`: after the first Create, `api GET /api/agent-profiles`
  lists `project-coordinator` and `browser eval "[...document.querySelectorAll('[data-testid=new-project-worker-profile] option')].map(o=>o.textContent)"`
  still reads `["Project default (project-worker)","default"]`; `browser select
  'testid=new-project-worker-profile' default` before Create makes the `POST
  /api/projects` body (`browser network --filter api/projects --bodies`)
  carry `worker_agent_profile_id` with that profile's id.

- **Browse server folders (`F32.browse-folder`).** Arrange an unregistered
  folder: `control-openhands fixture folder --name qa-project-workspace` (no
  `workspace open`; `api GET /api/workspaces` stays `{"workspaces":[],...}`).
  Open New project (`testid=sidebar-new-project`), fill the name and goal and
  `browser select 'testid=new-project-worker-profile' default`. Click
  `'role=button[name="Browse server folders"]'` (no test id):
  `testid=folder-browser-modal` opens titled `Browse server folders` with
  **Use this folder** (`testid=folder-browser-use`), and
  `browser count 'testid=new-project-modal'` is `0`. `testid=folder-browser-cancel`
  (and, reopened, `browser press Escape` or `browser mouse-click 20 980` on
  the backdrop) brings the form back with `browser value` of
  `new-project-name`, `new-project-goal` and `new-project-worker-profile`
  unchanged. Reopen; the browser starts at the server home
  (`<run>/private/home`): click `testid=folder-browser-up` twice,
  `testid=folder-browser-entry-workspace`,
  `testid=folder-browser-entry-qa-project-workspace`, then
  `testid=folder-browser-use`. `browser value 'testid=new-project-workspace'`
  is the folder's absolute path and
  `browser eval "[...document.querySelectorAll('[data-testid=new-project-workspace] option')].map(o=>o.textContent)"`
  is `["A new folder","<that path>"]` (`browser screenshot --feature
  F32.browse-folder --name used-folder`: a long path is cut off at the right).
  `browser select 'testid=new-project-workspace' ''` leaves only
  `A new folder`. Browse and use the folder again, `browser network --clear`,
  `browser click 'testid=new-project-create' --expect-url '/conversations/[0-9a-f-]+'`:
  `browser network --filter api/projects --bodies` shows one `POST` (`201`)
  whose `coordinator.working_dir` is the path and whose
  `worker_agent_profile_id` is the picked profile; `api GET
  /api/conversations/<coordinator> --pick workspace.working_dir` is the path
  and `api GET /api/workspaces` is still empty. With a source conversation
  picked first (`browser choose 'testid=new-project-source-search' '<title>'`),
  a browsed folder replaces the conversation's folder, the
  `new-project-source-picked` chip stays, and
  `testid=new-project-source-clear` keeps the browsed folder. Cancel the
  dialog and reopen it: the workspace is `` with one option. Listing error:
  `mkdir -p "$OH_VERIFY_RUN/workspace/qa-vanish/inner"`, browse into
  `qa-vanish`, `rmdir "$OH_VERIFY_RUN/workspace/qa-vanish/inner"` (outside the
  UI), click `testid=folder-browser-entry-inner`: `testid=folder-browser-error`
  reads `HTTP request failed (404 Not Found): {"detail":"Directory not found"}`
  and `browser enabled 'testid=folder-browser-use'` is `false`;
  `testid=folder-browser-up` clears the error and enables it. At `browser
  viewport phone` (drawer → `sidebar-new-project`) `browser bbox
  'testid=folder-browser-modal'` is x 19.5, 351 wide, `insideViewport` `true`
  (288 wide at x 16 at `browser viewport narrow`), and Use this folder plus
  Create make a project whose coordinator runs in the folder.

- **Docker-only backend (`F32.isolated-workspace`).** Save
  `$OH_VERIFY_RUN/private/launcher-env.json`, add
  `"OH_CONVERSATION_RUNTIME":"docker","OH_BIND_HOST":"127.0.0.1"`, run
  `control-openhands restart` and `doctor`: `api GET /server_info` has
  `conversation_runtime` `docker` and `available_conversation_runtimes` `[]`
  (no Docker daemon is needed for this check). `browser start`, open New
  project: `browser enabled 'testid=new-project-workspace'` and `browser
  enabled 'role=button[name="Browse server folders"]'` are `false`, the select
  has only `A new folder`, and `browser text 'testid=new-project-modal'`
  includes `This backend uses isolated workspaces. Host folders and projects
  cannot be attached.` Fill a name and Create: the `POST /api/projects` body
  has `coordinator.working_dir` `/workspace` (`201`) and the coordinator
  exists, idle, tagged `project=<id>`. The same notice shows at `browser
  viewport phone`. Restore `launcher-env.json`, `restart`, `doctor`.

- **Edit and delete (`F32.edit`).** On a second project's page click
  `testid=project-edit`; `browser value 'testid=edit-project-name'` is its
  name and `browser value 'testid=edit-project-goal'` its goal. Fill a new
  name (and goal) and click `testid=edit-project-save`:
  `testid=project-name` (and the goal under it) and `api GET
  /api/projects/<id>` (`name`, `description`) show them. Reload, reopen the
  pencil (`testid=project-edit`) and check `browser value
  'testid=edit-project-goal'` is the new goal, then click
  `testid=edit-project-delete`; the confirmation
  reads `Delete "<name>"? Its files and memory are deleted. Its conversations are kept.`
  `testid=confirm-button` opens the last page outside a project, the
  sidebar has no row for it, `api GET
  /api/projects/<id>` is `404`, and its coordinator is still in
  `control-openhands conversation list`. Run it at `browser viewport phone`
  too: `browser bbox 'testid=edit-project-modal'` is 351 px wide at x 19.5
  (288 px at x 16 at `browser viewport narrow`), `insideViewport` `true`, and
  the delete confirmation is inside the viewport (`--feature F32.edit --name
  phone-edit-dialog`).

- **Coordinator and board (`F32.coordinator`, `F32.board`).** Click
  `testid=project-open-coordinator` → `/conversations/<coordinator>`. Once it
  has replied, `browser hover 'testid=agent-message >> nth=-1'` and `browser
  count 'role=button[name="Branch from here"]'` is `0` (the same on a user
  message; `role=button[name="Copy to clipboard"]` is `1`). Send:
  `Start one conversation that writes wordcount.py and one that writes slugify.py, then tell me when both are finished.`
  Return to the project page without reloading (click
  `testid=project-sidebar-name`). Within the poll interval the two workers
  appear in `testid=project-group-working`; when they finish, they move to
  Idle (`testid=project-group-idle`), to `testid=project-group-resolved` with
  `Resolved automatically: …` when they resolved themselves (deepseek-flash
  workers usually do), or to `testid=project-group-needs_you` with the
  question shown if they asked one. Compare with
  `control-openhands api GET /api/projects/<id>/conversations`.

- **Resolve and Reopen (`F32.resolve`).** On an automatically resolved card,
  `testid=project-card-resolve` reads Reopen: it moves the card to Idle and
  removes `resolved` and `resolvenote`. On an open card click
  `testid=project-card-resolve`; the card moves to
  `testid=project-group-resolved` and the conversation's tags gain
  `resolved: user` with the others kept. Click Reopen on it; it moves back and
  `resolved` is gone.

- **Membership (`F32.membership`).** The project page offers no way to start or
  add a conversation: no New conversation button and no Add a conversation
  picker above the board. Ask the coordinator to start a
  worker; it joins the board with `project=<id>`. Remove it with
  `testid=project-card-remove` and confirm with `testid=confirm-button` (the
  dialog says `The conversation itself is kept.`); the card leaves the board,
  `api GET /api/conversations/<id>` still answers `200`, and its tags no
  longer have `project`, `turn` or `resolved`. The coordinator's card
  (`testid=project-coordinator`) has no Remove.

- **Files (`F32.files`).** `control-openhands browser upload-via 'testid=project-file-upload' <plan.md>`:
  a `testid=project-file` row with `data-source=user` and "Added by you";
  clicking the file name shows the text in `testid=project-file-preview`. Ask the
  coordinator `Save a project file named notes.md whose only content is the line: done. Do not run any other tools.`
  (`write_artifact`); its row has `data-source=agent` and `Saved by <title>`
  linking to `/conversations/<that conversation>`. Upload a PNG and a PDF and
  click each file name: `testid=project-file-preview` has `data-kind=image`
  and contains an `img`, and is itself an `iframe` with `data-kind=pdf` (the
  browser's PDF viewer). Any other file (a `.bin`) shows
  `No preview for this kind of file.` `testid=project-file-download` on a row saves
  the file; `testid=project-file-delete` opens the confirmation modal, and
  `testid=confirm-button` removes the row.

- **Attach (`F32.attach`).** In a worker, open the composer's **+** and click
  `testid=add-project-file-button`; `testid=project-file-picker` lists
  `testid=project-file-pick` rows (`browser text 'testid=project-file-picker'`
  reads `Add a file from this project`, each file name with its age (`qa-plan.md` `29s`), `Cancel`), and picking
  one attaches it to the message as a chip (`qa-plan.md` `MD`)
  (`testid=project-file-picker-cancel` closes it). In a conversation outside
  the project, the item is absent.

- **Memory (`F32.memory`).** A new project's page shows `Memory · 0` and
  the empty text. Ask the coordinator `Add one entry to the project memory saying: the helpers live at the workspace root. Do not run any other tools.`
  (`update_project_memory`); back on the project page `testid=project-memory`
  reads `Memory · 2` with `MEMORY.md` and a topic file
  (`testid=project-memory-file`). `control-openhands browser click 'testid=project-memory-file >> has-text=MEMORY.md >> role=button'`
  and `testid=project-memory-preview` shows its text.

- **Sidebar (`F32.sidebar`).** On the project page `browser text
  'testid=project-sidebar'` starts `PROJECT`, the name and `Coordinator agent`; in
  the sidebar click `testid=project-conversation >> has-text=Coordinator` with
  `--expect-url '/conversations/[a-f0-9-]+'`. In the coordinator its row reads `Coordinator agent`, its age and its state
  (`Idle` once its turn is over) and, once it saved a file, `1 file`; finished workers that resolved themselves sit under a folded
  `Resolved · N`. `testid=project-sidebar-name` opens the project page and
  **Back** (`testid=sidebar-projects-back`) opens the last page you were on
  outside the project (Home if none), where `testid=project-sidebar` is gone
  and `testid=sidebar-projects` is back.
  Open a resolved worker after `browser reload`: the Resolved group's toggle
  (`testid=project-panel-group-resolved-toggle`) has `aria-expanded=true` and
  `browser eval "[...document.querySelectorAll('aside [data-testid=project-conversation]')].map(e=>e.getAttribute('aria-current'))"`
  gives `page` for the worker's row only. At `browser viewport phone`,
  `testid=sidebar-mobile-menu-toggle` opens the drawer with the same list.
  Known failure (reproduced 2026-12-10, [#20030](https://github.com/OpenHands/OpenHands/issues/20030)): opening a resolved worker from the
  coordinator's mention (`testid=project-message-header >> testid=conversation-mention`,
  a client-side navigation) leaves the Resolved group folded
  (`aria-expanded=false`) and no row has `aria-current=page` until a reload.
  The page's own Back link: on `/projects/<id>` at desktop,
  `browser eval "[...document.querySelectorAll('[data-testid=project-page] a')].filter(a=>a.textContent.trim()==='Back').map(a=>a.getClientRects().length)"`
  is `[0]` (present but hidden) while `testid=sidebar-projects-back` is
  visible; the same after `browser click 'testid=sidebar-collapse-toggle'`
  (the collapsed rail's chevron has `aria-label` `Back`; to expand, `browser hover
  'role=link[name="OpenHands Logo"]'` and `browser click 'testid=sidebar-collapse-toggle' --force`:
  in the collapsed rail the toggle sits under the logo with `pointer-events-none`
  until hovered, so a plain second click does not expand it), and at `browser viewport 768x900`. At `browser viewport 767x900`
  and `browser viewport phone` it is `[1]` and the sidebar Back is hidden:
  `browser bbox 'testid=project-page >> role=link[name="Back"]'` is
  `insideViewport` above the title (screenshots `--feature F32.sidebar --name
  desktop-expanded-no-page-back`, `desktop-collapsed-no-page-back`,
  `phone-page-back`); tapping it opens the last page outside the project
  (Home after a direct `goto`).

- **Project tab (`F32.project-tab`).** In a worker click
  `testid=right-panel-toggle`; `browser snapshot 'testid=tabs-pane-header'`
  lists `tab "Project"` first. Click it: `testid=project-panel` shows
  `testid=project-panel-tab-files` (`Files · N`) with the groups
  `testid=project-panel-group-files-agents` and
  `testid=project-panel-group-files-user`. Click a file's name in
  `testid=project-panel-file` and `testid=project-file-preview` shows it;
  `testid=project-panel-file-attach` puts the file in the composer.
  `browser upload-via 'testid=project-panel-file-upload' <file>` adds a row and
  raises the count. Reopen the project page and check that both uploads are
  still listed as Added by you. `testid=project-panel-tab-prs` shows
  `testid=project-panel-prs-empty` until a conversation opens a pull request
  (rows `testid=project-panel-pr` need a git provider and a real PR). At
  phone width the panel toggle opens `/conversations/<id>/panel` with the same
  tab. A conversation outside a project has no Project tab.

- **Badge and headers (`F32.badge`, `F32.headers`).** In a worker,
  `testid=conversation-project-badge` shows QA F32 and leads to the project
  page. In the coordinator, each worker update renders as
  `testid=project-message-header` with `data-kind=update_from` and a
  `testid=conversation-mention` that opens the worker; no raw
  `[Update from` text is shown.

- **Turn into project (`F32.turn-into-project`).** `control-openhands
  conversation start --prompt "QA plan a tiny word counter. Reply with one short sentence. Do not run any tools." --wait`
  (call it the original, `<orig>`). On its page, `control-openhands browser
  click 'testid=conversation-name >> testid=ellipsis-button'` and `browser text
  'testid=turn-into-project-button'` → `Turn into project`; `browser press
  Escape`. Hover its sidebar row (`browser hover 'testid=conversation-card >>
  has-text=<title>'`), click `… >> testid=ellipsis-button`: the row menu has the
  same item. `browser press Control+k`, `browser type 'role=combobox[name="Search commands"]' project`:
  `browser snapshot 'testid=command-menu'` shows an option whose name starts
  `Turn into project Start a project from this conversation` (at desktop it
  ends with ` Run`). Press `Enter` (or click the item in either menu) and `browser wait-url '/conversations/(?!<orig>)'`; `browser
  toasts` shows `Starting project…`. Run `control-openhands conversation pause
  <coordinator>` right away (see Gotchas). `api GET /api/projects` has one
  project named after the original whose coordinator is the new page;
  `api GET /api/conversations/<coordinator>` has `working_dir` = the original's
  folder; `conversation events <coordinator> --kinds MessageEvent --from-start`
  starts with `[System: the user started this project from the conversation
  [<title>](conversation:<orig hex>).]`; the original's tags gain
  `turnedintoproject: <project id>`, its row shows no chip and Edit tags lists
  nothing new. Back on the original, the header menu, the row menu (the
  coordinator now has the same title: pick the row without the `Project:` chip,
  `… >> nth=1`) and Ctrl+K read `Open project` (`Go to the project started from
  this conversation`); clicking it opens `/projects/<id>` and no second project
  is created. The coordinator's row menu has no item. Delete the project
  (`F32.edit` steps): the original keeps its tag, but all three read `Turn into
  project` again. At `browser viewport phone` the header ⋮, the drawer row ⋮
  (`testid=sidebar-mobile-menu-toggle`, then hover the row) and the drawer's
  Search commands show the same items, and turning lands on the coordinator.
  The drawer's Search commands opens with its field focused: `browser type
  'role=combobox[name="Search commands"]' project` leaves the one option
  `Turn into project Start a project from this conversation` (selected), and
  `browser press Enter` runs it, closing the menu and the drawer.

- **Start from a conversation (`F32.start-from-conversation`).** Start a
  second conversation (`QA plan a slug helper. …`) and open New project
  (`testid=sidebar-new-project`). Click `testid=new-project-source-search`:
  `testid=new-project-source-list` lists it, but not a conversation turned into
  an existing project nor any project member. `browser fill
  'testid=new-project-source-search' zzz` → `No conversation outside a project
  matches`; fill `slug` and `browser press Enter --selector
  'testid=new-project-source-search'` picks it: `testid=new-project-source-picked`
  shows its title, `browser value 'testid=new-project-name'` is its title and
  `browser value 'testid=new-project-workspace'` its folder.
  `testid=new-project-source-clear` puts the workspace back to `` (A new folder)
  and keeps the name. Escape in the search closes the list, not the dialog.
  Fill `testid=new-project-name` `QA F32 from slug` first and pick it with
  `browser choose 'testid=new-project-source-search' '<title>'`: the name
  stays. Fill a goal and `control-openhands browser click 'testid=new-project-create'
  --expect-new-url '/conversations/'`; pause the coordinator. The project has the typed name and
  goal, the coordinator's first message names the picked conversation, which
  gains `turnedintoproject` and whose header menu reads `Open project`; the
  picker no longer lists it.

- **Load errors (`F32.load-error-retry`).** Last, because it restarts the
  stack. Open a project page and wait for its board, then `control-openhands
  service stop agent-server` (do not reload: a reload shows the
  backend-unavailable screen). `browser wait-text "Couldn't load the project's
  conversations."`: a **Retry** button (`role=button[name="Retry"]`) sits
  beside it; clicking it while the server is down keeps the error. Click
  **Back** (`testid=sidebar-projects-back`), then `browser back`: within a few seconds (the cached project shows first)
  `browser text 'testid=project-page'` reads `Couldn't load projects.` with
  Retry, never `Loading…`; `wait-text` alone also matches the sidebar's copy of
  that message. `control-openhands restart`, click Retry: the project,
  board, files and memory load without errors. At `browser viewport phone` the
  board's error and Retry fit the viewport.

## Gotchas

- `GET /api/projects/<id>/artifacts/<name>` answers
  `application/octet-stream` with `Content-Disposition: attachment`; the
  preview fetches it as text and renders it itself. Opening that URL in a tab
  downloads the file, which is expected.

- The board polls every 5 s and the files every 15 s; wait for them rather
  than reloading, which would hide a refresh bug.
- While a conversation is running, the server can return tags from before a
  PATCH; resolve a finished card, as the resolved banner does.
- `testid=project-sidebar` exists twice in a phone layout (the hidden desktop
  rail and the drawer); wait on the drawer's content or screenshot it rather
  than `browser wait 'testid=project-sidebar' --state visible`.
- Deleting a project clears its coordinator's tags; the coordinator stays in
  the conversation list. A turned project's former coordinator keeps the
  original's title, so Start from a conversation then lists two rows with that
  title.
- The coordinator of a turned project starts working at once, and its first
  message suggests looking the original up "with the OpenHands SDK skill, or
  with the OpenHands API". deepseek-flash has answered that by reading
  `env`, listing the checkout and calling the run's API with its key. Pause the
  coordinator (`conversation pause <id>`) as soon as the page lands unless the
  check needs its reply.
- Not mapped yet: the PRs view with real pull requests (their status and
  attention) and the `ready-pr` and `needs_you` card states. For the sidebar
  link, use a project conversation that opened a real PR. Click its
  `testid=project-conversation-pr` chip and `browser wait-tab 'github\.com/<owner>/<repo>/pull/<number>' --new`;
  the PR opens separately and the conversation row remains in Canvas. Without
  a recorded PR in the member's `pull_requests`, the chip is absent.
