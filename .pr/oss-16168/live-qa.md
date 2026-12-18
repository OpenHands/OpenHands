# OSS-16168 live QA evidence

Stacked Canvas head tested: `f2826c3a93948f041da7e538d6c40863690ec7fa`
Parent #20798 head: `a90756f69b423092c09d6929e7bd39cb85a844d8` (`vasco/factory-overview`)
Automation backend tested: OpenHands/automation#918 at `36affa016c97d437a8b5e543e3e2a06b525e7268` (`feat/merged-prs-metric-card-reads`)

Environment:
- Canvas + Automation local paired stack via `scripts/dev-with-automation.mjs` on `http://127.0.0.1:12000`
- Automation local path: `/workspace/project/automation`
- State directory: `/tmp/oss-16168-pr918-root/state`
- Automation DB: `/tmp/oss-16168-pr918-root/automation/automations.db`
- Demo factory: `fa1bb43e-5c9a-4732-b9a8-c8e2b7174384`
- Demo automation: `3705bdaf-c71b-47d7-af0b-90c5ff91bcbc`
- Run-scoped outcome run: `f4d113b6-686f-4704-aa92-dae468e1177a`

Observed result:
1. Automation #918 JSON read returned `merged-prs` scalar value `1.0` after one valid run-scoped outcome write.
2. Canvas rendered the declaration-driven card from `Factory.metric_cards` at value `1`.
3. A second valid run-scoped outcome write updated the card to `2` without page reload.
4. A page reload replayed the snapshot at `2`.

Screenshots:
- `live-qa-1.png`: real backend read rendered as 1.
- `live-qa-2-live-update.png`: live update to 2 without reload.
- `live-qa-2-replay.png`: reload/replay stays 2.

Drift note: the original evidence on this branch was captured before the backend split was published. These screenshots replace it and were rerun on the current Canvas head plus Automation #918. The post-QA Canvas changes before this run were test/evidence-only; product code remains the same declaration-driven implementation.


## Review-fix head note

- Review feedback fix commit: `196f588a2a950b0f0fe43ed0ff54649097999c2a`; CI refresh commit before this note: `da18673adcbef4300f46a3702d41a34ebd669ccb`.
- Product behavior change after the live screenshots: restored parent-stack `sample:` fixture cards and routed sample reads locally only.
- Installed live metric behavior and the Automation wire contract exercised by the screenshots are unchanged from the paired live QA path.
- Exact-head local verification after the review fix: focused factory tests passed (4 files, 90 tests) and `npm run lint` passed with existing unrelated warnings.
