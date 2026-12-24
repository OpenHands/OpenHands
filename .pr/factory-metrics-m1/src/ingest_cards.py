# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Data for the ingestion sheet (ingest.html): how each M1 card's facts get written.

Sources, data shapes, writers and compromises come from the review. The
quotes are John-Mason's review notes from the conversation that produced it.
Keys, payloads and limits follow automation main 1.42.0 plus PR #901, and the
names follow ../../factory-metrics/GLOSSARY.md. check_ingest.py validates every
key and write below against the automation service's own models.
"""

NOTES_URL = "https://app.beta.staging.all-hands-testing.dev/conversations/03462d51a2ff4ba9b3b6591ed9b39ece"
NOW = "2026-10-26T13:10:00Z"
PR = "pr:maven-2#723"

FLOW_EVENTS = {"type": "number", "kind": "flow", "reporting": "events"}
FLOW_HOURLY = {"type": "number", "kind": "flow", "reporting": "periods", "grain": "hour"}
LEVEL_HOURLY = {"type": "number", "kind": "level", "reporting": "periods", "grain": "hour"}
LEVEL_DAILY = {"type": "number", "kind": "level", "reporting": "periods", "grain": "day"}
BOOL_EVENTS = {"type": "boolean", "kind": "flow", "reporting": "events"}


def table_key(*columns):
    return {"type": "json", "reporting": "events", "shape": "table.v1", "columns": list(columns)}


def col(name, title, type_="string", **constraints):
    c = {"name": name, "title": title, "type": type_}
    if constraints:
        c["constraints"] = constraints
    return c


def v(key, type_, value):
    return {"key": key, "type": type_, "value": value}


# The one submission per merged PR (Proposed). Every key in it is
# reported for each event, so one effective_at and one dedupe_key fit them all.
PER_PR = {
    "values": [
        v("merged_prs", "number", 1),
        v("pr_merge_hours", "number", 1.6),
        v("pr_tokens", "number", 39100000),
        v("pr_cost_usd", "number", 19.55),
        v("pr_needed_fix_round", "boolean", False),
        v("pr_testing_retried", "boolean", True),
        v("pr_merge_retried", "boolean", False),
    ],
    "effective_at": "2026-10-26T12:41:00Z",
    "dedupe_key": PR,
}

# The one submission per hour from the usage automation. Every key in it is reported
# by the hour, so one period fits them all. It is sent again for the previous hour.
HOURLY_USAGE = {
    "values": [
        v("llm_calls", "number", 1839),
        v("tool_calls", "number", 1857),
        v("llm_tokens", "number", 145500000),
        v("llm_cache_hit_pct", "number", 0.958),
        v("tool_error_pct", "number", 0.073),
    ],
    "period": "2026-10-26T12",
}

MEDIANS = {"values": [v("pr_merge_hours_median", "number", 1.6), v("pr_tokens_median", "number", 39100000),
                      v("pr_cost_usd_median", "number", 19.55)], "period": "2026-10-26"}

ACTIVE_COLUMNS = [col("repo", "Repo"), col("issue", "Issue"), col("pr", "PR"), col("title", "Title"),
                  col("conversation", "Conv"), col("worker", "Worker"), col("started", "Started", "datetime")]
ACTIVE_ROWS = [
    ["maven-2", "#214", None, "Expand Maven MNG-7163 aggregating mojo",
     {"v": "fd948b1", "href": "/conversations/fd948b1"}, "expansion", "2026-10-26T12:48:00Z"],
    ["maven-2", "#464", "#723", "MNG-8168: surface extension-loading errors",
     {"v": "40c6ecb", "href": "/conversations/40c6ecb"}, "testing", "2026-10-26T12:21:00Z"],
]

# A card: title, the keys it reads, the read, sources [(label, text)], shape, writer,
# compromise, the review note (None when the notes do not name the card), gaps, and
# the writes [(caption, kind, body)]. kind is "outcome", "kv" or "key". same_as names
# the card whose keys and writes this card reuses.
CARDS = {
    "27": dict(
        keys={"merged_prs": FLOW_EVENTS, "merged_prs_hourly": FLOW_HOURLY},
        read="sum of <code>merged_prs</code> (option a) or <code>merged_prs_hourly</code> (option b), <code>group_by: day</code>. "
             "The headline is the last full day.",
        sources=[("a", "The worker that merges the PR."), ("b", "A GitHub metrics automation that runs through the day.")],
        shape="a. One event per merged PR, <code>dedupe_key</code> = PR.<br>b. Hourly count, a key reported per hour.",
        writer="a. Worker, with a token from the orchestrator.<br>b. The metrics automation.",
        compromise="none",
        note="27 -- Potential sources: a. spawned worker conversation job running responsible for doing the merge itself, "
             "b. separate automation job responsible for gh metrics that runs throughout the day. possible data shapes: "
             "a. record for each merged pr., b. count samples taken periodically and reported for a given period, probably "
             "hourly and then aggregated for daily display.",
        gaps=["Option a needs a worker outcome token (README section 4, item 3).",
              "One key is reported either for each event or by period, not both, so option b is its own key, "
              "<code>merged_prs_hourly</code>. The factory registers one of the two, and the card reads that one."],
        writes=[("Option a: the per-PR submission, from the merge worker. #8, #9, #12 to #15 and #25 read the same record.",
                 "outcome", PER_PR),
                ("Option b: the hourly count, from a GitHub metrics automation", "outcome",
                 {"values": [v("merged_prs_hourly", "number", 4)], "period": "2026-10-26T12"})],
    ),
    "8": dict(same_as="27", read="sum of <code>merged_prs</code> over the window, divided by its days: <code>headline: rate</code>, "
              "<code>per: day</code>.", note="8. Same as 27."),
    "9": dict(
        keys={"pr_merge_hours": FLOW_EVENTS, "pr_merge_hours_median": LEVEL_DAILY},
        read="M1: <code>last</code> of <code>pr_merge_hours_median</code>. With a service median: the median of <code>pr_merge_hours</code>.",
        sources=[("", "Same as #27. The merge record carries the merge time.")],
        shape="Same as #27", writer="Same as #27", compromise="Median (Metric card sheet 06)",
        note="9. Same as 27.",
        gaps=["The service has no median (Metric card sheet 06). An automation computes it each day and writes it as a key.",
              "A run token cannot read outcomes back. The median automation computes from GitHub, the system of record "
              "(pattern 2), not from the stored facts."],
        writes=[("Per PR: <code>pr_merge_hours</code> in the per-PR submission (see #27)", "outcome", None),
                ("M1 compromise: the daily medians, from one automation for #9, #13 and #14", "outcome", MEDIANS)],
    ),
    "13": dict(
        keys={"pr_tokens": FLOW_EVENTS, "pr_tokens_median": LEVEL_DAILY},
        read="M1: <code>last</code> of <code>pr_tokens_median</code>.",
        sources=[("a", "Laminar, if conversations carry a PR tag."), ("b", "An automation that reads agent traces.")],
        shape="One <code>pr_tokens</code> fact per PR, added up from the PR's conversations",
        writer="The merge worker, or the automation", compromise="Median (Metric card sheet 06)",
        note="13. Potential sources: a. laminar if we can link conversations to a PR via a tag or some other mechanism available "
             "in laminar. b. automation that computes from agent trace data. data shape: unknown. At most fine grain we could "
             "track conversations related to a PR and tokens per conversation. At most course grain we could have one token "
             "count number per PR. Worst case, automation could be responsible for computing the reported median storing data "
             "in KV Store. Card could just point to KV Store.",
        gaps=["Needs the tag convention: <code>factory_id</code>, <code>worker</code> and <code>pr</code> on every conversation "
              "(README section 4, item 4).",
              "The note's KV fallback is replaced: cards read outcome keys only, because a KV value has no history "
              "(README section 3, Proposed). The median is written as <code>pr_tokens_median</code> instead."],
        writes=[("Per PR: <code>pr_tokens</code> in the per-PR submission (see #27)", "outcome", None),
                ("M1 compromise: <code>pr_tokens_median</code> in the daily medians (see #9)", "outcome", None)],
    ),
    "14": dict(
        keys={"pr_cost_usd": FLOW_EVENTS, "pr_cost_usd_median": LEVEL_DAILY},
        read="M1: <code>last</code> of <code>pr_cost_usd_median</code>, <code>display.format: currency</code>.",
        sources=[("", "Conversation cost in Laminar or agent traces (<code>accumulated_cost</code>)")],
        shape="One <code>pr_cost_usd</code> fact per PR, in the same record as #13", writer="Same as #13",
        compromise="Median (Metric card sheet 06). Self-hosted models have no price, so this sample factory shows $0.",
        note="Most of the rest of these cards would be custom computed by an automation. #14 might be an exception -- we have "
             "another per PR card that is similar just counting a different value. costs are on conversations in laminar and "
             "agent traces.",
        gaps=["Same as #13."],
        writes=[("Per PR: <code>pr_cost_usd</code> in the per-PR submission (see #27)", "outcome", None)],
    ),
    "23": dict(
        keys={"orchestrator_tick_gap_minutes": FLOW_EVENTS, "orchestrator_tick_gap_median": LEVEL_DAILY},
        read="M1: <code>last</code> of <code>orchestrator_tick_gap_median</code>. Average, min and max of the gaps work today.",
        sources=[("a", "Laminar, orchestrator conversations by tag."), ("b", "The orchestrator reports start and end, or the duration."),
                 ("c", "A hook on orchestrator conversations.")],
        shape="The gap since the last tick, one event per tick. The last tick time is kept in KV.",
        writer="The orchestrator (single writer)", compromise="Median (Metric card sheet 06). Average, min and max work today.",
        note="23. Potential sources: a. laminar, pulling orchestrator conversations by tag. b. orchestrator worker itself reports "
             "start time, completion time or duration c. hook on the orchestrator conversations repots. data shape: a. "
             "orchestration conversation start times. b. worst case an automation pulls recent orchestration conversations by "
             "tag via openhands api and stores median in KV store. Card could point to KV Store.",
        gaps=["The only card that keeps state between writes (pattern 3). Safe only while one orchestrator run writes at a time. "
              "The sample factory's guard gives that today. The service has no guard yet (README section 4, item 8)."],
        writes=[("1. Read the last tick time", "kv", ("GET", "orchestrator_last_tick", None)),
                ("2. Write this tick's gap", "outcome",
                 {"values": [v("orchestrator_tick_gap_minutes", "number", 16.0)], "effective_at": NOW,
                  "dedupe_key": "tick:2026-10-26T13:10"}),
                ("3. Keep this tick's time for the next run", "kv", ("PUT", "orchestrator_last_tick", NOW)),
                ("M1 compromise, once a day: the median of the day's gaps", "outcome",
                 {"values": [v("orchestrator_tick_gap_median", "number", 16.0)], "period": "2026-10-26"})],
    ),
    "19": dict(
        keys={"host_occupancy": LEVEL_HOURLY},
        read="<code>avg</code> of <code>host_occupancy</code> over the window, a time-weighted mean of the hourly readings.",
        sources=[("", "An automation computes it")], shape="A level key reported per period", writer="An automation",
        compromise="Compare against the previous window, not an era",
        note="Most of the rest of these cards would be custom computed by an automation. ... Of the for discussion and to be "
             "decided cards the highest value ones are: (most valuable first) #19, #15, #25, #14, #12",
        gaps=["What \"occupancy\" counts is not written down: conversations that hold a run slot (METRICS.md). "
              "The automation needs that definition."],
        writes=[("Each hour, the mean number of conversations holding a run slot", "outcome",
                 {"values": [v("host_occupancy", "number", 7.52)], "period": "2026-10-26T12"})],
    ),
    "32": dict(
        keys={"active_conversations": table_key(*ACTIVE_COLUMNS)},
        read="The newest fact of <code>active_conversations</code>. A Table card has no <code>operation</code>.",
        sources=[("", "The OpenHands API, listing running conversations by tag")], shape="One <code>table.v1</code> snapshot",
        writer="The orchestrator at each step. Workers may also write, if each builds the full table from the API.",
        compromise="none",
        note="12. Potential sources -- a. orchestrator pushes a table record at each orchestration step, workers push when they "
             "touch a PR. (All done via script.) data shape: singe table record. Simple. ... oops by 12 I meant 32.",
        gaps=["The agent server's conversation search cannot filter by tag. The writer lists conversations and filters them "
              "itself (README section 3).",
              "A table holds at most 20 rows. <code>total_rows</code> carries the full count for the \"x of y rows\" footer."],
        writes=[("Each orchestrator step: the whole table, newest first", "outcome",
                 {"values": [v("active_conversations", "json", {"rows": ACTIVE_ROWS, "total_rows": 12})]})],
    ),
    "17": dict(
        keys={"conversations_by_worker": table_key(col("worker", "Worker"), col("conversations", "Conv", "integer")),
              "conversations_total": LEVEL_HOURLY},
        read="The newest fact of <code>conversations_by_worker</code>. The headline is <code>last</code> of "
             "<code>conversations_total</code>: the rows add up to 233, but the headline is 251.",
        sources=[("a", "Laminar."), ("b", "An automation that reads the OpenHands API or traces. Conversations are tagged by worker.")],
        shape="Same as #16", writer="An automation", compromise="none",
        note="17 -- Same just a more basic metric, conversation counts instead of token sums.",
        gaps=["A <code>json</code> key is reported for each event, not by period. \"One table per period\" means the automation "
              "writes a new snapshot each period with no <code>dedupe_key</code>, and the card shows the newest."],
        writes=[("Each hour: the table and its headline, in one submission", "outcome",
                 {"values": [v("conversations_by_worker", "json", {"rows": [["expansion", 61], ["implementation", 47],
                                                                            ["orchestrator", 41], ["testing", 40]], "total_rows": 6})]}),
                ("The headline key is reported by the hour, so it goes in its own submission", "outcome",
                 {"values": [v("conversations_total", "number", 251)], "period": "2026-10-26T12"})],
    ),
    "20": dict(
        keys={"host_load": table_key(col("metric", "Metric"), col("mean", "Mean", "number"), col("vs_prev", "vs prev", "number")),
              "host_non_idle_pct": LEVEL_HOURLY},
        read="The newest fact of <code>host_load</code>. The headline is <code>last</code> of <code>host_non_idle_pct</code>.",
        sources=[("", "An automation computes it")], shape="One <code>table.v1</code> per period, plus a headline key",
        writer="An automation", compromise="none", note="#20 is just a table metric with a headline. Easy.",
        gaps=["Reads <code>/var/log/sysstat</code> on the host that runs the agent server, so the automation must run there "
              "or be able to reach it."],
        writes=[("Each hour: the load table", "outcome",
                 {"values": [v("host_load", "json", {"rows": [["%user", {"v": 1.16, "f": "1.16%"}, {"v": 1.13, "f": "1.13x"}],
                                                              ["%iowait", {"v": 0.05, "f": "0.05%"}, {"v": 2.32, "f": "2.32x"}]]})]}),
                ("And its headline", "outcome", {"values": [v("host_non_idle_pct", "number", 4.11)], "period": "2026-10-26T12"})],
    ),
    "28": dict(
        keys={"llm_calls": FLOW_HOURLY},
        read="sum of <code>llm_calls</code>, <code>group_by: hour</code>, <code>headline: rate</code>, <code>per: hour</code>.",
        sources=[("a", "Laminar, if traces carry the factory ID."), ("b", "An automation that reads trace events.")],
        shape="A key reported per hour, written more than once an hour", writer="One automation for #28 to #30",
        compromise="Compare against the previous window, not an era",
        note="28, 28, 30 these should be pretty easy to get from laminar if we can inject factory id and get data by time -- these "
             "are just sums across conversation within a period. If we don't have laminar we would use an automation to compute "
             "this from agent trace event data at some interval. If the metric is reported by hour my inclination would be to "
             "compute it more than once an hour and take latest so a single automation failure wouldn't leave us with missing "
             "data. Perhaps that is being too careful.",
        gaps=["Each run also re-reports the previous hour, so a report made part-way through an hour does not stay as its final "
              "value. The latest report for an automation, period and dimension set wins.",
              "Not yet checked: that Laminar can add up child spans by tag over a time range (README section 3)."],
        writes=[("Every 15 minutes: the current hour so far, for #28 to #30, #21 and #22", "outcome",
                 dict(HOURLY_USAGE, period="2026-10-26T13")),
                ("And the previous hour again, now complete", "outcome", HOURLY_USAGE)],
    ),
    "29": dict(same_as="28", keys={"tool_calls": FLOW_HOURLY},
               read="sum of <code>tool_calls</code>, <code>group_by: hour</code>, <code>headline: rate</code>, <code>per: hour</code>.",
               note="28, 28, 30 these should be pretty easy to get from laminar if we can inject factory id and get data by time -- these are just sums across conversation within a period."),
    "30": dict(same_as="28", keys={"llm_tokens": FLOW_HOURLY},
               read="sum of <code>llm_tokens</code>, <code>group_by: hour</code>, <code>headline: rate</code>, <code>per: hour</code>. "
                    "Tokens are prompt plus completion tokens.", note="28, 28, 30 these should be pretty easy to get from laminar if we can inject factory id and get data by time -- these are just sums across conversation within a period."),
    "31": dict(same_as="30", read="sum of <code>llm_tokens</code>, <code>group_by: day</code>, the last full day. No new key and no new write.",
               note="31 show that same data can be represented differently by changing period and display type."),
    "15": dict(
        keys={"pr_needed_fix_round": BOOL_EVENTS},
        read="<code>count_true</code> divided by <code>count</code> of <code>pr_needed_fix_round</code>: <code>operation: ratio</code>, "
             "a share bar with \"3 of 20 merged PRs\".",
        sources=[("", "An automation computes it")], shape="Proposed: one boolean fact per PR (<code>pr_needed_fix_round</code>)",
        writer="An automation", compromise="none",
        note="Of the for discussion and to be decided cards the highest value ones are: (most valuable first) #19, #15, #25, #14, #12",
        gaps=["The writer is an automation, and one submission per merged PR is also proposed (see #27). The merge worker "
              "can only send these facts if it knows the PR's review history."],
        writes=[("In the per-PR submission (see #27), or from an automation that reads the PR's review history", "outcome", None)],
    ),
    "25": dict(same_as="15", keys={"pr_testing_retried": BOOL_EVENTS},
               read="The ratio of <code>pr_testing_retried</code>, as #15.", note="Of the for discussion and to be decided cards the highest value ones are: (most valuable first) #19, #15, #25, #14, #12"),
    "12": dict(same_as="15", keys={"pr_merge_retried": BOOL_EVENTS},
               read="The ratio of <code>pr_merge_retried</code>, as #15.", note="Of the for discussion and to be decided cards the highest value ones are: (most valuable first) #19, #15, #25, #14, #12"),
    "21": dict(
        keys={"llm_cache_hit_pct": LEVEL_HOURLY},
        read="M1: <code>avg</code> of <code>llm_cache_hit_pct</code>. Later: the ratio of cached to prompt tokens over the window.",
        sources=[("", "Laminar, or an automation")], shape="Cached and prompt token counts per hour", writer="An automation",
        compromise="Same as #22", note="#22, #21 might come from laminar",
        gaps=["M1 has no ratio of two keys, so the automation writes a percent per hour. The mean of hourly percents is not the true "
              "ratio over the window. Writing <code>llm_cached_tokens</code> and <code>llm_prompt_tokens</code> as well keeps the "
              "true ratio possible later.",
              "Proposed: the automation writes a fraction from 0 to 1 (0.958), because <code>display.format: percent</code> and a share bar both read it as one."],
        writes=[("In the hourly usage submission (see #28)", "outcome", None)],
    ),
    "22": dict(same_as="21", keys={"tool_error_pct": LEVEL_HOURLY},
               read="M1: <code>avg</code> of <code>tool_error_pct</code>. Later: tool errors divided by tool calls.",
               note="#22, #21 might come from laminar"),
    "16": dict(
        keys={"spend_by_worker": table_key(col("source", "Source"), col("tokens", "Tokens", "number")),
              "spend_per_issue_median": LEVEL_HOURLY},
        read="The newest fact of <code>spend_by_worker</code>. The headline is "
             "<code>last</code> of <code>spend_per_issue_median</code>.",
        sources=[("a", "Laminar."), ("b", "An automation that reads the OpenHands API or traces. Conversations are tagged by worker.")],
        shape="One <code>table.v1</code> per period. The headline is a second key.", writer="An automation", compromise="none",
        note="16 -- Not sure what card type this would be. Is it a table with a headline value or something that computes a bunch of "
             "medians from source data? Not sure. The data could come from a. laminar or b. OpenHands API calls or trace data "
             "computed by an automation script. Each line in the table is worker and conversations are tagged with their worker. "
             "Then we are computing token stats from the conversations with that tag, presumably at some period of time.",
        gaps=["Needs the tag convention (README section 4, item 4). The mistagged <code>glm</code> row shows what a wrong tag looks like."],
        writes=[("Each hour: the spend table", "outcome",
                 {"values": [v("spend_by_worker", "json", {"rows": [["qwen · implementation", {"v": 13800000, "f": "13.8M"}],
                                                                    ["glm (mistagged, n=2)", {"v": 2000000, "f": "2.0M"}]],
                                                           "total_rows": 5})]}),
                ("And its headline", "outcome", {"values": [v("spend_per_issue_median", "number", 33300000)], "period": "2026-10-26T12"})],
    ),
    "18": dict(
        keys={"duration_by_stage": table_key(col("stage", "Stage"), col("minutes", "Duration", "number")),
              "slowest_stage_minutes": LEVEL_HOURLY,
              "worker_duration_minutes": FLOW_EVENTS},
        read="The newest fact of <code>duration_by_stage</code>, with a bar on <code>minutes</code>, scale <code>max</code>. The headline is "
             "<code>last</code> of <code>slowest_stage_minutes</code>, a second key the automation writes with the table.",
        sources=[("", "Same as #16. Duration is the last event's timestamp minus the first (<code>events/search</code>, "
                      "<code>sort_order</code> <code>TIMESTAMP</code> or <code>TIMESTAMP_DESC</code>, <code>limit=1</code>), or the time "
                      "spent <code>running</code>. Count finished conversations only.")],
        shape="Same as #16. The headline is a second key. A headline has no template, so its text is the declaration's <code>unit</code>, \"slowest stage\", and it does not name the row.",
        writer="An automation, or each worker writes its own duration when it finishes", compromise="none",
        note="18 -- This is looking at conversation lengths (wall clock time) by worker tag. I am not sure if conversation duration is "
             "provided by an OpenHands api call or if we can get that from laminar or if we need to extract it from a trace or "
             "compute it by looking at conversation start time and last event time. ... Conversation duration has no exact source "
             "-- conversations have events and events have timestamps.",
        gaps=["If each worker writes its own duration, a Table card still needs the median per stage. M1 has no median and no "
              "grouping by dimension, so an automation must still build the table."],
        writes=[("Each hour: the median duration of each stage, from an automation", "outcome",
                 {"values": [v("duration_by_stage", "json", {"rows": [["Expansion", {"v": 11.5, "f": "11.5m"}],
                                                                      ["Implementation", {"v": 36.3, "f": "36.3m"}]]})]}),
                ("And its headline, the largest stage", "outcome",
                 {"values": [v("slowest_stage_minutes", "number", 36.3)], "period": "2026-10-26T12"}),
                ("Option: each worker, when it finishes. Not enough on its own for M1.", "outcome",
                 {"values": [v("worker_duration_minutes", "number", 36.3)], "effective_at": NOW,
                  "dedupe_key": "conversation:40c6ecb", "dimensions": {"stage": "implementation"}})],
    ),
}
