# OSS-16168 live QA evidence

Stacked Canvas implementation head: `9b90f15f9e124a5e03c59c181ff267ac33cf81d1`
Parent #20798 head: `a90756f69b423092c09d6929e7bd39cb85a844d8` (`vasco/factory-overview`)
Automation backend head: `6b1a6e2085bbc4bde392d27ee57c0d173dbee30b` (`pr-917-merged-prs`)

Environment:
- Canvas + Automation local paired stack via `scripts/dev-with-automation.mjs` on `http://127.0.0.1:12000`
- Automation local path: `/workspace/project/automation`
- State directory: `/tmp/oss-16168-state-live`
- Demo factory: `ca797072-7eeb-41a4-bdb8-5ba7766abdb5`
- Demo automation: `5eefaff2-79ef-4592-8f3e-6e23cc3aafc3`
- Run-scoped outcome run: `c9e98c28-4904-4539-8c62-f4636d73304c`

Observed result:
1. JSON read returned `merged-prs` scalar value `1.0` after one valid run-scoped outcome write.
2. Canvas rendered the declaration-driven card from `Factory.metric_cards` at value `1`.
3. A second valid run-scoped outcome write updated the card to `2` without page reload.
4. A page reload replayed the snapshot at `2`.

Screenshots:
- `live-qa-1.png`: real backend read rendered as 1.
- `live-qa-2-live-update.png`: live update to 2 without reload.
- `live-qa-2-replay.png`: reload/replay stays 2.

The earlier fixture-only QA is intentionally separate from this paired live evidence.
