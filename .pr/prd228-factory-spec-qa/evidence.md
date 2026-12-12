# PRD-228 factory spec QA interface evidence

## Frontend under test

- Branch: `prd228-factory-spec-qa`
- Draft PR: https://github.com/OpenHands/OpenHands/pull/20638
- Hidden route: `/automations/factory-spec-qa`
- Verification environment: local isolated `scripts/dev-with-automation.mjs` stack on port 12001, never production.

## Backend refs tested

- PR #878 preflight stack prerequisite: `16038324647a67d5e249969398b917db640912cf`
- PR #879 outcome stream prerequisite: `b0b8d968890134d4f57cbe92fd6950ea8e2f33b1`
- PR #881 protection: `3380133952b770f34a827e88e78239dc09998464`
- Local disposable fixture repo for #881 compatibility: `/tmp/prd228-qa-plugins` commit `82fce7bd621e7ed17eaae92ef0d2371c0852873d`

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

## PR #881 protection QA

Environment:

- State directory: `/tmp/prd228-pr881-protection-state`
- Browser route: `https://work-2-bixbbnqeeloeehhd.prod-runtime.all-hands.dev/automations/factory-spec-qa`
- Source fixture: `/tmp/prd228-qa-plugins`, path `factories/pr-review-protection`, ref `master`

Scenario and actual results:

1. Ran install preflight against the actual #881 backend using a protection-only fixture. Result: `valid: true`, one member `review`, no warnings/errors.
2. Installed spec-managed factory `4e695501-850e-48c0-b64c-295313f63545` with member automation `d7dbd396-ad1b-4cb3-abbf-f22bcdfb2020`.
3. Allowed read path: loaded the factory and member successfully. Direct API read with the isolated session key returned `spec_managed: true` and `automation_count: 1`.
4. Managed member generic detach probe: rejected with HTTP `409` and message: `This automation is managed by factory spec prd-228-qa-factory. Update the factory spec instance instead of editing this automation directly.`
5. Managed member generic plugin patch probe: rejected with HTTP `409` and the same message.
6. Managed member generic delete probe: rejected with HTTP `409` and the same message.
7. Unmanaged control: created unmanaged factory `456086e6-2601-49cd-b804-be927c2df515`; generic rename succeeded with `spec_managed: false`.

Blocker found while testing #881:

- Generic rename of the spec-managed factory itself was allowed. The response updated factory `4e695501-850e-48c0-b64c-295313f63545` to `PRD-228 QA Factory generic rename probe` while preserving `spec_managed: true`. If OSS-16006 expects factory-level generic writes to be rejected, this is a backend gap.
- `Factory.MD` description was not part of #881 verification. The installed factory read returned `description: null` against #881; Factory.MD loading belongs to the separate OSS-16009/#872 sequence.

Screenshots:

- `pr881-protection-controls.png`
- `pr881-protection-results.png`

## Frontend checks

- `npm test -- src/api/automation-service/automation-service.api.test.ts` passed: 58 tests.
- `npm run lint` passed with existing warnings only; no errors.
