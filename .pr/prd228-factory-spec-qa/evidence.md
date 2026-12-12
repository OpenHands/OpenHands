# PRD-228 factory-spec QA interface evidence

This evidence is for the draft QA-only Agent Canvas interface at `/automations/factory-spec-qa`. All runs used isolated local Agent Canvas stacks through `scripts/dev-with-automation.mjs`; no production settings or production data were changed.

## Frontend under test

- Frontend branch: local QA branch for the OpenHands/OpenHands draft PR.
- Frontend route: `/automations/factory-spec-qa`.
- Verification commands run locally:
  - `npm run check-translation-completeness` — passed.
  - `npx --yes npm@11.12.1 exec vitest -- src/api/automation-service/automation-service.api.test.ts --run` — 57 tests passed.
  - `npx --yes npm@11.12.1 run lint` — passed with existing warnings only.

## Backend refs exercised

| Automation PR | Purpose | Head ref | Head SHA | Result |
| --- | --- | --- | --- | --- |
| OpenHands/automation#878 | Factory-spec preflight prerequisite | `oss-16005-factory-spec-preflight` | `278e4c09c84119bcee6928623df2184774069d49` | Install preflight UI called unreleased backend successfully. |
| OpenHands/automation#879 | Outcome stream prerequisite | `oss-16010-outcomes-stream-name` | `b0b8d968890134d4f57cbe92fd6950ea8e2f33b1` | Plugin outcome preflight UI returned manifest `outcomes.stream_name = "code-review"`; stream-filtered factory outcome read returned expected 404 for a dummy factory. |
| OpenHands/automation#880 | Factory-spec install | `oss-15999-factory-spec-install` | `f94af907722455db2b278d6428786d15989eafe1` | Valid preflight, invalid install validation/no-side-effects, successful install, and idempotent retry were exercised. |

## Disposable fixtures

| Fixture | Path | Commit | Notes |
| --- | --- | --- | --- |
| Preflight-only fixture | `/tmp/prd228-preflight-plugins` | `7fd62790e781c745f7c087f2aac6469793a4b035` | Used for #878 compatibility before outcome metadata existed in the backend. |
| Outcome fixture | `/tmp/prd228-qa-plugins` | `57a9fe467a7b55a8ceeecc0e5b907035c0fa0d81` | Includes plugin outcome metadata for #879. |
| Install fixture | `/tmp/prd228-install-plugins` | `57267c0520e69c6fa90031848fc1daff9f69bb94` | Two-member spec-managed factory with cron triggers and no LLM requirement. |

## Scenarios and actual results

### #878 preflight

- Stack launched with `OH_AUTOMATION_GIT_REF=278e4c09c84119bcee6928623df2184774069d49`.
- UI source/path/ref: `/tmp/prd228-preflight-plugins`, `factories/pr-review`, `master`.
- Action: clicked `Run install preflight`.
- Actual result: success response with `valid: true`, factory source/path, rendered inputs, and member details.
- Screenshot: `./pr878-preflight-ui.png`.

### #879 outcome stream prerequisite

- Stack launched with `OH_AUTOMATION_GIT_REF=b0b8d968890134d4f57cbe92fd6950ea8e2f33b1`.
- UI source/path/ref: `/tmp/prd228-qa-plugins`, `automations/review`, `master`.
- Action: clicked `Preflight plugin outcomes`.
- Actual result: success response included:
  - `manifest.outcomes.stream_name: "code-review"`
  - `name: "prd228-review-automation"`
  - expected config schema and trigger template.
- Action: read outcome values with a dummy factory ID and `stream_name=code-review`.
- Actual result: backend returned `404 Factory not found`, confirming the UI sent a real stream-filtered request rather than using mock data.
- Screenshot: `./pr879-outcome-preflight-ui.png`.

### #880 install, validation, provenance, and retry

- Stack launched with `OH_CANVAS_SAFE_STATE_DIR=/tmp/prd228-pr880-state` and `OH_AUTOMATION_GIT_REF=f94af907722455db2b278d6428786d15989eafe1`.
- Backend log confirmed: `Using git (f94af907722455db2b278d6428786d15989eafe1)`.
- UI source/path/ref: `/tmp/prd228-install-plugins`, `factory`, `master`.
- Action: clicked `Run install preflight` with `{"repository":"OpenHands/OpenHands"}`.
- Actual result: success response with `valid: true`, two members (`member-0`, `member-1`), cron triggers, same-repository provenance, and rendered configs.
- No-side-effect check after preflight: sqlite counts were `factories=0`, `automations=0`.
- Action: enabled isolated mutation acknowledgement, changed inputs to `{}`, and clicked `Install factory spec`.
- Actual result: `422` with `factory_inputs_invalid` and message `'repository' is a required property`.
- No-side-effect check after invalid install: sqlite counts were `factories=0`, `automations=0`.
- Action: restored inputs to `{"repository":"OpenHands/automation"}` and clicked `Install factory spec`.
- Actual result: success response created factory `c67fdf11-89b5-49c5-8163-f278a3c8c3fd`, `spec_managed: true`, `spec_identifier: prd-228-qa-factory`, `automation_count: 2`, member IDs `member-0` and `member-1`, and full `spec_metadata`/`factory_spec_metadata` provenance.
- Action: clicked `Install factory spec` again with the same identifier/source/ref.
- Actual result: success response returned the same factory ID and same automation IDs (`6bbfa2d2-940a-448c-a05c-37e30570771b`, `86987f4e-2112-48c3-9bfd-be0ff977638c`).
- Retry no-duplication check: sqlite counts were `factories=1`, live `automations=2`, with member IDs `member-0` and `member-1`.
- Screenshot: `./pr880-install-retry-result.png`.

## Remaining blockers / expected follow-ups

- Factory.MD description loading, generic member-edit protection, update preview/apply/delete, and full outcome values/aggregate success cases require their corresponding stacked automation PRs to be available and tested with exact heads.
- The #879 stream read used a dummy factory ID because the install-capable backend was validated separately on #880; integrated end-to-end outcome writes/reads should be repeated once the outcome-stream and install/update stacks are composed.
