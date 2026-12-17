<p align="right"><b>DRAFT 1</b> · <a href="../../DRAFTS.md">how the drafts differ</a></p>

# Factory dashboard: candidate metrics

Source: `OpenHands-Collab/intel-experiments` checkpoint reports
(`docs/checkpoints/reports/`) and weekly reports (`docs/weekly-reports/`),
read against the card types proposed in
[OpenHands/OpenHands PR #20068](https://github.com/OpenHands/OpenHands/pull/20068)
(`.pr/factory-metrics/index.html`, sheets 05 and 10-11).

Every metric below is one we actually computed by hand, repeatedly, across
checkpoint rounds, to answer a real question about the `maven-2` factory.
The point of this list is not to invent new things to measure — it is to
take the measurements this project already trusts and give them a
permanent, always-current home instead of a point-in-time markdown/PDF
report. Real example values (from the 2026-10-26 13:10 snapshot's
`slot_policy` era, and the 2026-10-26 whole-period summary) are shown
to make the mockup concrete; they are not live data.

## Why this beats the checkpoint/weekly report format

- A checkpoint is a snapshot someone has to remember to run and read.
  A card is always current and takes no attention until something moves.
- The reports repeatedly reconstruct the same comparison by hand
  (era-over-era, regime-over-regime). A card's `window`/`compare` fields
  do that automatically.
- A PDF can't flag "this number is thin" or "this window overlapped an
  outage" — our reports do that by hand every time (outage-overlap flags,
  small-n caveats). The card states in sheet 06 (small sample, stale, no
  data) are built for exactly this.

## Leader set — "is the factory worth running?" (9 cards; sheet 11's cap is 8 — see note below)

| # | Metric | Card type | Real example (slot_policy era / whole-period) |
|---|---|---|---|
| 1 | Throughput — merged PRs / day | MC-03 sparkline | climbed 0.50 → 0.88 → 1.09 → **1.74**/hr across 4 regimes |
| 2 | PR → merge lead time, median | MC-02 number+trend | **1.6h** (slot_policy) vs 2.3h prior era, −30% |
| 3 | Review coverage | MC-04 percent | **19/20 (95%)** merged, issue-linked PRs got ≥1 bot review |
| 4 | Real-work share of merged PRs | MC-04 percent | **82.7%** real work · 10.9% Dependabot · 6.4% self-config |
| 5 | Merge retry rate | MC-04 percent, down is good | **12%** of PRs needed >1 merge attempt (qwen) |
| 6 | Cost per merged PR | MC-02 number+trend | median **39.1M tokens**/issue |
| 7 | Cost per merged PR (USD) | MC-02 number+trend | **illustrative only** — $19.55 = 39.1M tok × a stated **placeholder** $0.50/M tok rate; this project has no real $/tok figure because it serves self-hosted qwen/glm, which carry no litellm price entry. Included at the requester's explicit ask to show the card shape a project *with* metered billing would see; the "illus." badge is load-bearing, not decorative |
| 8 | Rework rate — needed a review fix-round | MC-04 percent, down is good | **15%** (3/20); 85% merged clean on the first review |
| 9 | Spend by pipeline / model | MC-06 breakdown | tokens by model: qwen vs. the 2 mistagged `glm` rows |

## Operator set — "is the pipeline healthy right now?" (uncapped, scrolling)

| # | Metric | Card type | Real example |
|---|---|---|---|
| 1 | Conversations by worker type | MC-06 breakdown | expansion 61 · implementation 47 · testing 40 · merge 19 · reviewer 23 · orchestrator 41 |
| 2 | Worker duration by stage, p50/p90 | MC-08 duration split | expansion 11.5m · implementation 36.3m · testing 24.7m · merge 10.0m (median) |
| 3 | Host occupancy, time-weighted mean | MC-02 number+trend | **7.52** (slot_policy) vs 6.80 (stability), +11%, peak flat at ~17-18 |
| 4 | Host CPU / I-O load, time-weighted mean | MC-06 breakdown | **%user 1.16%, %system 0.66%, %iowait 0.05%** (slot_policy era vs stability: 1.13x / 1.53x / 2.32x); host stays far from saturated (peak single-sample non-idle 22.8%) |
| 5 | LLM cache hit rate | MC-04 percent, up is good | mean **95.8%**, flat across every regime |
| 6 | Tool-call error rate | MC-04 percent, down is good | **7.3%** (occupancy policy) vs 8.8% at launch |
| 7 | Orchestrator tick cadence, median interval | MC-02 number | **16.0 min** between ticks (slot_policy) |
| 8 | KV-cache budget in use, this replica | MC-05 progress to target | live context tokens ÷ **786,432** token pool per replica (the measured Qwen ceiling) |
| 9 | Testing-worker crash/stall retry rate | MC-04 percent, down is good | **20%** (4/20) of PRs had a testing-worker crash silently retried |
| 10 | Run success rate by variant (A/B) | MC-07 variant comparison (later) | agent-v12 (control) 91.2% vs agent-v13 (candidate) 93.1%, n too small to call |
| 11 | Throughput by week, whole experiment | MC-09 series chart (later) | 4 regimes, conversations/hr 8.9 → 10.8 → 15.1 → 20.6 |

## Notes on provenance

- Leader rows 1-5, 8 and operator rows 1-3, 5-6, 9 come straight out of
  `issue_stats_report.md`, `review_stats_report.md`, `worker_stats_report.md`,
  `merge_size_analysis_report.md` and `orchestration_context_report.md`
  for the `2026-10-26 13:10` snapshot's `slot_policy` era.
- Leader row 6 and operator row 1 use the whole-period
  `2026-10-26-maven-2-experiment-summary.md` worker-type table.
- Leader row 7 (Cost per merged PR, USD) has **no real source** — it is a
  fabricated figure by design, flagged as such on the card itself. It
  exists only because a developer asked to see the card shape for a
  $-denominated cost metric; do not treat the $19.55 as a real number for
  this project, or copy this card into a factory that actually has one.
- Operator row 4 (Host CPU / I-O load) comes from
  `sysstat_metrics/era2_to_era3_report.md` for the same snapshot — real
  `/var/log/sysstat` samples on the one host running this factory's agent
  server, split at the stability → slot_policy era boundary. It is the
  companion breakdown to leader-adjacent "Host occupancy" (operator row 3):
  occupancy counts *conversations holding a run slot*; this counts actual
  *host CPU/I-O time* spent, which is a materially different, and smaller,
  number (peak single-sample non-idle only 22.8% — nowhere near saturated
  even at the busiest observed moment).
- Operator row 8 (KV-cache budget) comes from the serving-limit
  investigation (`2026-11-04-qwen-serving-limit.md`) — it is the one
  metric here that is about the shared LLM endpoint, not the pipeline,
  and is the clearest real-world fit for the sheet's MC-05 "progress to
  target" card: a hard ceiling (786,432 tokens/replica), a current live
  value, and a status color before the cliff described in that report.
- Operator rows 10-11 use the "later" card types (MC-07, MC-09) from the
  design sheet on purpose, to show the developers a concrete need for
  them beyond the hypothetical examples already in the PR.

## New cards (revised draft only, #28-#31)

Shown on `experiment-dashboard-revised.html`. Computed from the run's call-level datasets in
`docs/weekly-reports/2026-10-26-maven-2-experiment-summary-data/`:
`llm_call_metrics/llm_calls_maven2_qwen.jsonl.gz` (139,067 qwen calls) and
`tool_call_metrics/tool_calls_maven2.jsonl.gz` (140,311 tool calls).
Tokens are `prompt_tokens + completion_tokens`.

| # | Metric | Card type | Real example |
|---|---|---|---|
| 28 | LLM calls per hour | MC-03 sparkline | **1,839**/hr in the occupancy-policy regime (10-26 01:28 → 14:07) vs 1,138 in the tick-lock regime, +61.6%. Matches `regime_trend_report.md` |
| 29 | Tool calls per hour | MC-03 sparkline | **1,857**/hr vs 1,153, +61.1%. About one tool call per LLM call |
| 30 | Tokens per hour | MC-03 sparkline | **145.5M**/hr vs 85.0M, +71.2%. 99.7% of tokens are prompt tokens |
| 31 | Tokens per day | MC-09 series chart | **2.80B** on Oct 25, the last full UTC day. 10.1B over the whole 5.3-day run. Oct 21 and Oct 26 are partial days, and Oct 24 had a ~9h outage with no calls |

The sparklines on #28-#30 show the last 24 full UTC hours (10-25 14:00 → 10-26 13:00).

### #32 Active conversations (table card)

A full-width table card (4 columns × 3 rows, a new size beyond S/T/L) listing the 12 conversations
running now, newest first. Columns: repo, issue, PR (— if none yet), title (PR title if a PR exists,
else issue title), conversation ID (7 chars, linked to `/conversations/<id>`), worker type, start time (UTC).

The five `maven-2` rows are real conversations with `execution_status: running` in the 13:10
snapshot's `conversations.jsonl`, with PR titles from `github_prs.jsonl`. The seven `maven-3` rows are
made up to show a second repo and the `doc` and `qa` worker types, which the snapshot does not have.
