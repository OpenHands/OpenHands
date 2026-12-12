# PRD-228 factory spec QA interface evidence

## Frontend under test

- Branch: `prd228-factory-spec-qa`
- Draft PR: https://github.com/OpenHands/OpenHands/pull/20638
- Hidden route: `/automations/factory-spec-qa`
- Verification environment: local isolated `scripts/dev-with-automation.mjs` stack on port 12001, never production.

## Backend refs tested

- PR #878 preflight stack prerequisite current head: `94d2521f283e6573a666ccbc1038a660b589cbdb` (earlier QA also used `16038324647a67d5e249969398b917db640912cf`)
- PR #879 outcome stream prerequisite: `b0b8d968890134d4f57cbe92fd6950ea8e2f33b1`
- PR #881 protection current head: `e9dd509726d0e41930ac77e2c1029140706e3f43` (also spot-checked earlier head `3380133952b770f34a827e88e78239dc09998464` before the PR advanced)
- PR #882 Factory.MD description current head: `c06c4b803425df2c19c949e15b50ec5585130444`
- Local disposable fixture repo: `/tmp/prd228-qa-plugins` commit `8b9400bd2157e3b3631061d56ca1c9838e6ef4a6` (includes the earlier #881 fixture commit `82fce7bd621e7ed17eaae92ef0d2371c0852873d`)

## PR #879 outcome stream QA

Environment:

- State directory: `/tmp/prd228-pr879-outcome-state`
- Browser route: `https://work-2-bixbbnqeeloeehhd.prod-runtime.all-hands.dev/automations/factory-spec-qa`
- Source fixture: `/tmp/prd228-qa-plugins`, path `automations/review`, ref `master`

Scenario and actual results:

1. Ran outcome plugin preflight against the actual #879 backend. Result: valid manifest with outcome stream metadata accepted.
2. Created disposable factory `07dc4c39-4079-4b9a-b9b9-23e97b6d5ec5` with `reviews_posted` outcome key.
3. Installed disposable automation `050b90a4-8572-4737-a4bf-e55a63033324` into that factory.
4. Submitted one valid outcome fact with body:
   ```json
   {
     "values": [{"key": "reviews_posted", "type": "number", "value": 5}]
   }
   ```
   Result: `stored: 1`, `duplicates: 0`.
5. Read stream-filtered values with `stream_name=code-review`. Result included one value with `value: 5`, `automation_id: 050b90a4-8572-4737-a4bf-e55a63033324`, and `stream_name: code-review`.
6. Read stream-filtered aggregate with `operation=sum`. Result: `value: 5`, `count: 1`, `stream_name: code-review`.
7. Repeated values and aggregate reads with blank/whitespace stream name. Result: same single row/value returned without stream filtering.

Screenshot:

- `pr879-outcome-success-values-aggregate.png`

## PR #882 Factory.MD description QA

Environment:

- State directory: `/tmp/prd228-pr882-factorymd-state`
- Browser route: `https://work-2-bixbbnqeeloeehhd.prod-runtime.all-hands.dev/automations/factory-spec-qa`
- Backend ref: `c06c4b803425df2c19c949e15b50ec5585130444`
- Fixture ref: `/tmp/prd228-qa-plugins` commit `8b9400bd2157e3b3631061d56ca1c9838e6ef4a6`

Scenario and actual results:

1. Installed spec-managed factory from resolved fixture `factories/pr-review-protection`, which contains `Factory.MD`.
   - Factory ID: `99e6a8fe-6a25-4d78-a74b-5a4ffa6bc20e`
   - Preflight: HTTP `200`, `valid: true`
   - Install: HTTP `201`
   - Read: HTTP `200`, `spec_managed: true`, `automation_count: 1`
   - Description read from API: `# PRD-228 Protection QA Factory\n\nFactory.MD loaded for spec-managed protection testing.\n`
   - UI rendered the Markdown heading and paragraph in the Factory.MD description card.
2. Installed spec-managed factory from resolved fixture `factories/pr-review-no-description`, which does not contain `Factory.MD`.
   - Factory ID: `2cc8a328-f9ed-4bd5-a6aa-e99f34e58bed`
   - Preflight: HTTP `200`, `valid: true`
   - Install: HTTP `201`
   - Read: HTTP `200`, `spec_managed: true`, `automation_count: 1`
   - Description read from API: `null`
   - UI showed the empty-state text: `No stored factory description is loaded yet.`

Deferred by request:

- Refresh/clear behavior on update was not exercised here; that belongs to the later lifecycle/update milestone.

Evidence files:

- `pr882-factorymd-api-results.json`
- `pr882-with-factorymd-description.png`
- `pr882-without-factorymd-empty-description.png`

## PR #881 protection QA

Environment:

- Current-head state directory: `/tmp/prd228-pr881-current-state`
- Browser route: `https://work-2-bixbbnqeeloeehhd.prod-runtime.all-hands.dev/automations/factory-spec-qa`
- Source fixture: `/tmp/prd228-qa-plugins`, path `factories/pr-review-protection`, ref `master`

Current-head scenario and actual results (`e9dd509726d0e41930ac77e2c1029140706e3f43`):

1. Ran install preflight against the actual #881 backend using a protection-only fixture. Result: HTTP `200`, `valid: true`.
2. Installed spec-managed factory `1e064c9c-217e-49a0-9777-2dbd4ee44ab8` with member automation `2feeff6d-8854-44fa-bd8f-5a44dab91d02`.
3. Allowed read path: direct API read with the isolated session key returned HTTP `200`, `spec_managed: true`, and `automation_count: 1`.
4. Managed member generic detach probe: rejected with HTTP `409` and message: `This automation is managed by factory spec prd-228-current-qa-factory. Update the factory spec instance instead of editing this automation directly.`
5. Managed member generic plugin patch probe with a changed plugin value: rejected with HTTP `409` and the same message.
6. Managed member generic delete probe: rejected with HTTP `409` and the same message.
7. Unmanaged control: created unmanaged factory and generic rename succeeded with HTTP `200`, `spec_managed: false`.

Blockers found while testing #881 current head:

- Generic rename of the spec-managed factory itself is still allowed. The response updated factory `1e064c9c-217e-49a0-9777-2dbd4ee44ab8` to `managed generic rename probe` while preserving `spec_managed: true`. If OSS-16006 expects factory-level generic writes to be rejected, this is a backend gap.
- A no-op-looking managed member plugin patch that repeated the existing plugin source returned HTTP `200`; a changed plugin value correctly returned HTTP `409`. If the intended protection is to reject every generic PATCH carrying `plugin`, even when unchanged, this is also a backend gap.
- `Factory.MD` description was not part of #881 verification. The installed factory read returned `description: null` against #881; Factory.MD loading belongs to the separate OSS-16009/#872 sequence.

Evidence files:

- `pr881-current-protection-results.json`
- `pr881-protection-controls.png` and `pr881-protection-results.png` are browser screenshots from the earlier same-day #881 UI probe before the PR head advanced.

## Frontend checks

- `npm test -- src/api/automation-service/automation-service.api.test.ts` passed: 58 tests.
- `npm run lint` passed with existing warnings only; no errors.

## OSS-16007 lifecycle update/delete QA (#883)

Backend under test: `OpenHands/automation` PR #883 at `47d5da0f7a5cf173c46c752539b5cf5c8eae99d2`.

Fixture source: local isolated git URL `file:///tmp/prd228-qa-plugins`, `repo_path: factories/lifecycle`.

Fixture refs:

- `prd228-lifecycle-v1` -> `a06499b6eae40e825fd0c37db20a6bff98925fb7`
- `prd228-lifecycle-v2` -> `44aca3d99cfa1a9b948741b1e1dbd4ebab8039fd`
- `prd228-lifecycle-v3-clear` -> `de6e83cd1217f22e2abb800c14df7394851730ad`

API scenario factory: `eb589a2b-1590-41bf-a104-8b295547a75e`. Unrelated automation preserved after delete: `0c120a73-0bdd-426c-912e-cce988a610bb`.

Results:

1. Installed v1 successfully (`201`). Factory description loaded from `Factory.MD`; member count was 1.
2. Previewed v2 update successfully (`200`) without writes. The persisted factory still had the v1 description and 1 member after preview.
3. v2 preview showed before/after member ref and resolved SHA changes for `review`, plus a non-destructive `triage` member add.
4. Applied v2 successfully (`200`). Factory description refreshed to the v2 `Factory.MD`; member count became 2.
5. Previewed v3-clear successfully (`200`). Preview showed `review` ref/resolved SHA update and destructive `triage` member removal.
6. Applied v3-clear without confirmation returned `409`; persisted factory stayed at v2 description and 2 members.
7. Applied v3-clear with confirmation successfully (`200`). Factory description cleared to `null`; member count became 1.
8. Deleted the spec-managed factory successfully (`200`). Reading the deleted factory returned `404`, while the unrelated automation still returned `200`.

Evidence:

- Full API evidence: `pr883-lifecycle-api-results.json`
- Browser API preservation check: `pr883-browser-delete-results.json`
- Browser screenshots:
  - `pr883-browser-01-v1-installed.png`
  - `pr883-browser-02-v2-preview-no-write.png`
  - `pr883-browser-03-v2-applied-description-refresh.png`
  - `pr883-browser-04-v3-destructive-preview.png`
  - `pr883-browser-05-v3-rejected-without-confirm.png`
  - `pr883-browser-06-v3-applied-description-cleared.png`
  - `pr883-browser-07-managed-delete.png`

Earlier-stack retest notes on #883 stack:

- OSS-16009 Factory.MD behavior was retested through lifecycle v1/v2/v3-clear: load, refresh, and clear all behaved as expected.
- OSS-16006 scope clarification applied to the QA UI: spec-managed factory generic rename/delete controls are labeled as diagnostic probes, not normal edit controls. No-op member patch requests are no longer treated as a blocker; changed member patch protection remains covered by prior #881 evidence.

Additional #883 member protection smoke:

- Member automation `8df9b531-9c47-4071-bda0-666fd98ebf4c` from a v1 spec-managed factory returned `409` for generic detach (`PATCH factory_id: null`).
- The same member returned `409` for a changed generic plugin patch.
- The member remained readable afterward (`200`).
- Evidence: `pr883-protection-smoke-results.json`.
