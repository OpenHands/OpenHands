# Marketplace review · PR #20858

[Design and source comparison](design.html) · [Product revision 77fb790510](https://github.com/DevinVinson/OpenHands/commit/77fb7905109090567ac9f3113e1446c44b35c167)

These recordings show the experimental Customize experience on a running build of Agent Canvas 1.54.0 with a private local Agent Server 1.71.1. The prototype data lives in an isolated home. No model ran. The default model setting was gpt-5.6 without an API key. No Slack workspace, OAuth token, or other account was used.

## Installed apps · #20559

| [Before · c4c494a0](baseline.webm) | [After · 77fb7905](after.webm) |
| --- | --- |
| ![Only three catalog apps](baseline.png) | ![Four apps including the local demo](after.png) |
| The active extension appears in the sidebar but Apps shows three results and zero installed. | The same sidebar entry appears. Apps shows four results and one installed. The Demo page card identifies Local as its source. |

For this pair, build each revision independently. Follow the launch, doctor and onboarding steps below in separate fresh runs, omitting the extra skill, MCP servers and profiles. Use the same demo app install command and enable it before turning on Marketplace. I used `--run-id baseline --port-from 18600` and `--run-id after --port-from 18800`. Both runs used Agent Server 1.71.1, identical app files and Chromium at 1440 × 900.

```sh
control-openhands api PATCH /api/canvas-extensions/installed/demo-page --data '{"enabled":true}' --write --pick body.enabled
control-openhands browser goto /apps
control-openhands browser wait testid=canvas-extension-card-demo-page
control-openhands browser goto /settings/experimental
control-openhands browser wait 'a[href="/extensions/demo-page/hello"]'
control-openhands browser click testid=experimental-switch-marketplace --force
control-openhands browser click testid=sidebar-skills-link
control-openhands browser click testid=marketplace-tab-app
control-openhands browser text testid=marketplace-result-summary
```

## Six short walkthroughs

Open a WebM in a browser or download the raw file if GitHub shows a binary preview. The recordings are silent and run about 48 seconds in total.

| Workflow | What to check | Still frames |
| --- | --- | --- |
| [01 · Discovery · 7 s](discovery.webm) | Turn on Marketplace, follow Customize, group by source, open Sources and browse Local. | [All](catalog.png) · [Sources](sources.png) · [Local](local.png) |
| [02 · MCP servers · 11 s](connections.webm) | Open DeepWiki. Compare the two rows, try a duplicate name, then a new name. Inspect the profiles in the removal prompt. Cancel both dialogs and return to the filtered list. | [Assignments](connections.png) · [Name](name.png) · [Removal](remove.png) |
| [03 · Skills · 7 s](skill.webm) | Open agent-creator, switch the preview to README.md, inspect profile usage and go back. | [Selected file](readme.png) · [Profiles](skill-usage.png) |
| [04 · Plugins · 9 s](plugin.webm) | Install release-notes, check the change of action, then confirm removal and watch Install return. | [Same name across sources](plugins.png) · [Replace warning](replace.png) |
| [05 · Apps · 8 s](app-lifecycle.webm) | Enable the demo app, approve its code, open the registered page, return and disable it. The demo renders its own backend-view availability message. Its frontend page works without the optional bridge. | [Desktop](app.png) · [Phone](phone-app.png) |
| [06 · Templates · 8 s](templates.webm) | Open AGENTS.md Maintainer, check the GitHub requirement, then follow Set up to the filtered Automate gallery. Searching for Custom automation separately returns zero results. | [Permissions](integrations.png) · [Search](custom-filter.png) |

![Two DeepWiki installations with different agent assignments](connections.png)

## Reproduce on an isolated local stack

Use Node 24, the locked dependencies, uv and a Playwright Chromium installation. Run from the repository root. The commands below use the repository verification CLI. The unique temporary directory keeps the run separate from an existing Canvas installation.

```sh
export PATH="$PWD/.agents/skills/verify-openhands/scripts:$PATH"
export OH_VERIFY_HOME="$(mktemp -d)"
export OH_VERIFY_RUN="$(control-openhands launch --new --run-id marketplace-proof --port-from 18400 --print-run)"
control-openhands doctor
control-openhands fixture skill --name release-checklist --trigger release-review --body "Review release notes and highlight changes that need migration steps."
control-openhands onboard --skip
control-openhands browser viewport 1440x900
control-openhands browser goto /settings/experimental
```

### Disposable setup data

Run these only on the new run. The API calls arrange data. The six recordings show the actual UI interactions.

```sh
control-openhands api POST /api/settings/mcp/Work-Wiki --data '{"transport":"http","url":"https://mcp.deepwiki.com/mcp"}' --write --pick status
control-openhands api POST /api/settings/mcp/Personal-Wiki --data '{"transport":"http","url":"https://mcp.deepwiki.com/mcp","enabled":false}' --write --pick status
control-openhands api POST /api/canvas-extensions/install --data "{\"source\":\"$PWD/src/fixtures/canvas-extensions/demo-page\"}" --write --pick body.name
control-openhands browser reload
control-openhands browser click testid=experimental-switch-marketplace --force
control-openhands browser click testid=sidebar-skills-link
control-openhands browser wait testid=marketplace-tab-mcp
control-openhands browser screenshot --feature F33 --name catalog
```

After the Local walkthrough, add the two profile assignments and reload the catalog. The local default profile follows the global MCP switches.

```sh
control-openhands api POST /api/agent-profiles/Research --write --data '{"agent_kind":"openhands","llm_profile_ref":"default","mcp_server_refs":["Work-Wiki"]}' --pick body.name
control-openhands api POST /api/agent-profiles/Personal --write --data '{"agent_kind":"openhands","llm_profile_ref":"default","mcp_server_refs":["Personal-Wiki"]}' --pick body.name
control-openhands browser goto /marketplace
control-openhands browser click testid=marketplace-tab-mcp
control-openhands browser fill testid=skills-search-input DeepWiki
control-openhands browser record start --feature F33 --name connections --fps 12
control-openhands browser click testid=catalog-entry-mcp-deepwiki
control-openhands browser wait testid=marketplace-item-panel-usage
control-openhands browser click testid=marketplace-item-primary-action
control-openhands browser fill testid=mcp-install-name Work-Wiki
control-openhands browser fill testid=mcp-install-name Team-Wiki
control-openhands browser click 'role=button[name="Cancel"][exact]'
control-openhands browser click 'role=row >> has-text=Work-Wiki >> role=button[name="Uninstall"]'
control-openhands browser click testid=cancel-button
control-openhands browser click testid=marketplace-item-back
control-openhands browser record stop
```

### Replacement precondition

After the release-notes walkthrough, copy the packaged sample to the private home. Reload Plugins and search for city-weather to see both sources. Install that copy through the service, then inspect the default catalog item to see Replace. The screenshot shows the temporary path belonging to this isolated run.

```sh
mkdir -p "$OH_VERIFY_RUN/private/home/.agents/plugins"
cp -R node_modules/@openhands/extensions/plugins/city-weather "$OH_VERIFY_RUN/private/home/.agents/plugins/"
control-openhands browser goto /marketplace
control-openhands browser click testid=marketplace-tab-plugin
control-openhands browser fill testid=skills-search-input city-weather
control-openhands api POST /api/plugins/install --write --data "{\"source\":\"$OH_VERIFY_RUN/private/home/.agents/plugins/city-weather\"}" --pick body.name
control-openhands browser goto /marketplace/openhands-extensions/plugins/city-weather
control-openhands browser text testid=marketplace-item-primary-action
# Check that the label is Replace before opening the confirmation.
control-openhands browser click testid=marketplace-item-primary-action
control-openhands browser screenshot --feature F33 --name replace
control-openhands browser click testid=cancel-button
control-openhands stop
```

**Coverage limits** — Captured on Chromium at 1440 × 900, with a 390 × 844 app check and a 1440 × 1000 template search. The discovery clip omits a pause before the toggle. The walkthroughs show creation and removal prompts for MCP, and the replacement prompt for plugins, without submitting those actions. The plugin install and uninstall and app enable and disable were completed. No automation was created. Source totals vary as fixtures are added. Cloud and live LLM behavior are outside this demonstration.
