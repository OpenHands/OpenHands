# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Sheets for the DRAFT 3 Metric card (metric-card.html)."""
from cards import mc, share
from kit import bars, board, json_block, level, pin, sheet, spark, spec, status, table

# maven-2 run, from experiment-dashboard-revised.html and METRICS.md.
MERGED_DAILY = [9, 11, 8, 13, 11, 16, 14, 21, 19, 27, 33, 53]
TOK_DAILY = [0.85, 1.41, 1.82, 1.21, 2.80, 2.00]
TOK_HOURLY = [180.3, 110.8, 126.4, 147.1, 160.3, 98.6, 89.1, 123.0, 107.0, 101.9, 100.7, 108.3,
              152.0, 161.3, 103.7, 87.4, 116.9, 133.3, 160.1, 145.1, 135.5, 169.7, 191.9, 203.4]
LLM_HOURLY = [2062, 1704, 1554, 1936, 1743, 1350, 1309, 1492, 1319, 1346, 1311, 1447,
              1918, 2079, 1431, 1277, 1541, 1721, 1907, 2065, 1715, 1957, 2358, 2282]
TOOL_HOURLY = [2059, 1740, 1581, 1965, 1744, 1366, 1307, 1523, 1352, 1342, 1295, 1466,
               1928, 2166, 1432, 1334, 1529, 1727, 1904, 2069, 1726, 1989, 2375, 2286]
RATE_7D = sum(MERGED_DAILY[-7:]) / 7

D, P, O = "Declaration", "Dashboard", "Service"


def anatomy():
    p = {k: i for i, k in enumerate(["title", "value", "unit", "link", "delta", "compare", "viz", "foot_l", "foot_r"], 1)}
    card = mc("Tokens per day", "2.80B", unit="Oct 25", link=True,
              delta="▲ 1.59B · +131%", tone="info", compare="vs prev day · 1.21B",
              viz=bars(TOK_DAILY, states=["complete"] * 5 + ["partial"], reported=[None, None, None, (15, 24), None, (13, 24)],
                       width=244, height=150, labels=["Oct 21", "Oct 26"]),
              foot_l="99.7% prompt", foot_r="10.1B total · 5.3 days", size="T", n=31, p=p)
    art = board(card, "Metric card · T · 1:1", style="grid-template-columns:276px")
    rows = [
        (pin(1), "Title", "<code>display.title</code>, or the card's title override", D + " (default), " + P, level("M1")),
        (pin(2), "Headline", "<code>result.value</code>, shaped by the headline mode", O, level("M1")),
        (pin(3), "Unit and window label", "<code>display.unit</code>, or a window label: <code>result.window</code>, or the bucket's date for \"last full bucket\"", D + ", " + O, level("M1")),
        (pin(4), "Link", "<code>link.url</code>. The whole card is the link.", D, level("M1")),
        (pin(5), "Change chip", "<code>value</code> − <code>previous.value</code>. Arrow and tone from <code>display.direction</code>. Percentage points for a percent.", "UI, from " + O, level("M2")),
        (pin(6), "Compare label", "<code>previous.window</code> and <code>previous.value</code>", O, level("M2")),
        (pin(7), "Chart", "<code>result.points[]</code>: <code>time</code>, <code>value</code>, <code>state</code>, <code>reported</code>, <code>expected</code>", O, level("M3")),
        (pin(8), "Badge slot", "Target badge (<code>target</code>), or a fact the plugin names (here: the prompt share)", D + ", " + P, level("M6")),
        (pin(9), "Footer text", "<code>result.count</code> as <i>n</i>, <code>as_of</code>, or a total", O, level("M1")),
    ]
    detail = table(["", "Part", "Reads", "Set by", "Level"], rows)
    read = """{ "card_id": "tokens-per-day", "as_of": "2026-10-26T13:10:00Z",
  "result": { "type": "time_series", "value": 2.80e9, "count": 26112,
    "headline": "last_full_bucket",
    "window": { "label": "all", "until": "2026-10-26T13:10:00Z" },
    "previous": { "value": 1.21e9, "window": { "since": "2026-10-24", "until": "2026-10-25" } },
    "bucket": { "type": "time", "unit": "day" },
    "points": [
      { "time": "2026-10-24T00:00:00Z", "value": 1.21e9, "state": "complete", "reported": 15, "expected": 24 },
      { "time": "2026-10-25T00:00:00Z", "value": 2.80e9, "state": "complete", "reported": 24, "expected": 24 },
      { "time": "2026-10-26T00:00:00Z", "value": 2.00e9, "state": "partial",  "reported": 13, "expected": 24 } ] } }"""
    body = (f"<p>Every part of the card, switched on. #31 from the revised dashboard is drawn here. The table says where each part's value comes from, and which level adds it. "
            f"<b>Set by</b> means: the plugin's declaration, the card's saved dashboard options, or the service's read. {status('proposed')}</p>"
            + spec(art, "Parts and fields", "Read shape: DRAFT 2's <code>MetricTimeSeriesRead</code>, plus three DRAFT 3 fields: <code>headline</code>, and <code>state</code>, <code>reported</code>, <code>expected</code> on each point.",
                   detail + json_block(read)))
    return sheet("01", "anatomy", "Card anatomy", "One layout for every Metric card. Parts appear only when the level and options turn them on.", body)


def levels():
    out = []
    # M1
    c = mc("Host occupancy, time-weighted mean", "7.52", foot_r="as of 13:10 UTC", n=19)
    out.append(spec(board(c, "M1 · S", style="grid-template-columns:276px"), f"{level('M1')} Number",
                    "A headline aggregate over the window. Format, unit and link. No change row.",
                    table(["Needs", ""], [("Operation", "<code>avg</code> of a level key reported per hour"),
                                          ("Window", "<code>24h</code> <code>7d</code> <code>30d</code> <code>all</code>, or follow the dashboard"),
                                          ("States", "No data shows <code>—</code>, never 0. See sheet 05.")])))
    # M2
    c = mc("PR → merge, median", "1.6h", link=True, delta="▼ 0.7h · −30.4%", tone="good", compare="vs prev 7d · 2.3h",
           foot_r="n = 20 · as of 13:10 UTC", n=9)
    out.append(spec(board(c, "M2 · S", style="grid-template-columns:276px"), f"{level('M2')} Compare",
                    "The previous window of the same length, and a change chip coloured by <code>direction</code>.",
                    table(["Needs", ""], [("Compare", "<code>previous_window</code> only in M1. #9 compared against the previous era. In M1 it compares against the previous 7 days."),
                                          ("Change", "Absolute and relative. A percent shows percentage points (\"▲ 4 pp\"). Under 0.5% shows \"No change\"."),
                                          ("No prior data", "The chip is hidden and the label reads \"No prior data\".")])
                    + f"<p>The numbers are the page's era comparison, relabelled. {status('open')} The median needs M7, or a median the automation writes (sheet 06).</p>"))
    # M3
    c = mc("Merged PRs per day · whole run", "53", unit="Nov 2 · last full day",
           viz=bars(MERGED_DAILY, width=510, height=150, labels=["Oct 21", "Nov 2"]),
           foot_r="n = 267 · whole period", size="L", n=27)
    out.append(spec(board(c, "M3 · L", style="grid-template-columns:repeat(2,276px)"), f"{level('M3')} Time chart",
                    "Buckets over the window. A sparkline in S, bars in T and L. The headline can be the last full bucket.",
                    table(["Needs", ""], [("Bucket", "<code>hour</code> <code>day</code> <code>week</code>. Default: <code>24h</code> → hour; <code>7d</code>, <code>30d</code>, <code>all</code> → day."),
                                          ("States", "Each point has a <code>state</code>. The open bucket is hatched (sheet 04)."),
                                          ("Headline", "\"Last full bucket\" leaves out the open bucket.")]), wide=True))
    # M4
    c = mc("Rework rate · needed a fix round", "15%", link=True, compare="3 of 20 merged PRs",
           viz=share(15, "warn"), foot_l="target < 10%", foot_l_tone="warn", foot_r="n = 20 · as of 13:10 UTC", n=15)
    out.append(spec(board(c, "M4 · S", style="grid-template-columns:276px"), f"{level('M4')} Share",
                    "A ratio of one boolean key: <code>count_true / count</code>. A 0 to 100% bar and an \"x of y\" line.",
                    table(["Needs", ""], [("Operation", "<code>ratio</code>, numerator <code>count_true</code>, denominator <code>count</code>"),
                                          ("Read", "<code>numerator</code> and <code>denominator</code> on the result"),
                                          ("Bar", "Always 0 to 100%. The fill takes the target badge's tone, as in DRAFT 1.")])
                    + f"<p>{status('open')} Share bar as a Metric card option (drawn here) or a separate Percent type.</p>"))
    # M5
    c = mc("LLM calls per hour", "1,839", link=True, viz=spark(LLM_HOURLY, partial_last=True),
           foot_l="▲ +61.6%", foot_l_tone="info", foot_r="vs prev 24h · 1,138", foot_style="padding-top:8px", n=28)
    out.append(spec(board(c, "M5 · S", style="grid-template-columns:276px"), f"{level('M5')} Rate and hour bucket",
                    "The headline is the window total divided by the window length in the rate unit.",
                    table(["Needs", ""], [("Rate unit", "<code>per</code>: <code>hour</code> <code>day</code> <code>week</code>. Of the sum (default) or the count."),
                                          ("Rules", "Flow keys only. Not over <code>all</code>. The open bucket is not counted. A missing period counts as zero."),
                                          ("Chart", "Each point in the rate unit. The open hour is dashed. The page's 24 hours are drawn with the last one open, to show the state.")])))
    # M6
    c = mc("Throughput · merged PRs", f"{RATE_7D:.1f}", unit="/ day", link=True, viz=spark(MERGED_DAILY[-7:]),
           foot_l="target 50 / day", foot_l_tone="warn", foot_r="last 7 full days", foot_style="padding-top:8px", n=8)
    out.append(spec(board(c, "M6 · S", style="grid-template-columns:276px"), f"{level('M6')} Target badge",
                    "One target number and a direction. The badge is green when the target is met and amber when it is not.",
                    table(["Needs", ""], [("Target", "<code>target: { value, direction }</code>. No warn and critical levels in M1: those were for MC-05."),
                                          ("Owner", f"{status('open')} the plugin, the user, or both (a default the user can change).")])
                    + f"<p>#8 now reads {RATE_7D:.1f} / day, from #27's last 7 full days. The revised page showed 70, which came from the removed card #1.</p>"))
    body = (f"<p>The proposed M1 cut is levels M1 to M6. {status('proposed')} Each level adds to the one above it. Each artboard is a card from the revised dashboard, with its badge number.</p>"
            + "".join(out))
    return sheet("02", "levels", "Levels M1 to M6", "What each level adds, drawn on a real card.", body)


def options():
    a = mc("Tokens per hour", "145.5M", unit="/ hour", link=True, viz=spark(TOK_HOURLY, partial_last=True),
           foot_l="▲ +71.2%", foot_l_tone="info", foot_r="vs prev 24h · 85.0M", foot_style="padding-top:8px", n=30)
    b = mc("Tokens per day", "2.80B", unit="Oct 25", link=True,
           delta="▲ 1.59B · +131%", tone="info", compare="vs prev day · 1.21B",
           viz=bars(TOK_DAILY, states=["complete"] * 5 + ["partial"], reported=[None, None, None, (15, 24), None, (13, 24)],
                    width=244, height=150, labels=["Oct 21", "Oct 26"]),
           foot_r="10.1B total · 5.3 days", size="T", n=31)
    art = board(a + b, "Same key, two saved views", style="grid-template-columns:repeat(2,276px)")
    rows = [
        ("Size", "S", "T", "S T L W"),
        ("Chart", "sparkline", "bars", "none, sparkline, bars, share bar"),
        ("Window", "<code>24h</code>", "<code>all</code>", "follow the dashboard, <code>24h</code> <code>7d</code> <code>30d</code> <code>all</code>"),
        ("Bucket", "hour", "day", "from the window, <code>hour</code> <code>day</code> <code>week</code>"),
        ("Headline", "rate", "last full bucket", "window total, rate, last full bucket, latest"),
        ("Rate unit", "<code>per: hour</code>", "—", "<code>hour</code> <code>day</code> <code>week</code>; of sum or count"),
        ("Compare", "previous window", "previous window", "none, previous window"),
        ("Title, target", "default", "override", "default from the declaration, or an override"),
    ]
    detail = (table(["Option", "#30", "#31", "Values in M1"], rows)
              + f"<p>The declaration names the key (<code>tokens</code>, a flow key reported per hour) and the operation (<code>sum</code>). Both cards come from it. {status('proposed')}</p>"
              + f"<p>#31 compared against a chosen day (\"vs Oct 23 · 1.82B\", the day before the outage). That is M9. In M1 it compares against the previous day, Oct 24, which the outage cut short: 1.21B, +131%. {status('decided')} No month bucket, rate unit, <code>90d</code> or <code>ytd</code>.</p>")
    rate_cards = "".join(mc("Merged PRs", v, unit=u, viz=spark(MERGED_DAILY[-7:]),
                            foot_r=f, foot_style="padding-top:8px") for v, u, f in [
        (f"{sum(MERGED_DAILY[-7:])}", "last 7 days", "window total"),
        (f"{RATE_7D / 24:.2f}", "/ hour", "rate · last 7 full days"),
        (f"{RATE_7D:.1f}", "/ day", "rate · last 7 full days"),
        (f"{RATE_7D * 7:.0f}", "/ week", "rate · last 7 full days")])
    art2 = board(rate_cards, "One key, four headline modes, window 7d")
    body = (f"<p>Options saved with the dashboard change how a card shows its data, not what it measures. #30 and #31 read the same key. {status('proposed')}</p>"
            + spec(art, "#30 and #31", "Two saved views of one declared card.", detail, wide=True)
            + "<h3 style='margin:18px 0 6px;font-size:15px'>Headline modes</h3>"
            + "<p>The same merged-PR key in four headline modes. A rate leaves out the open bucket, and a window total counts it as \"so far\". " + status('decided') + "</p>"
            + art2)
    return sheet("03", "options", "Dashboard options", "How one declared card becomes several cards on the dashboard.", body)


def bucket_states():
    states = ["complete", "complete", "complete", "missing", "complete", "partial"]
    vals = [0.85, 1.41, 1.82, None, 2.80, 2.00]
    reported = [None, None, (15, 24), None, None, (13, 24)]
    c = mc("Tokens per day", "2.80B", unit="Oct 25",
           viz=bars(vals, states=states, reported=reported, width=244, height=150, labels=["Oct 21", "Oct 26"]),
           foot_r="5 of 6 days reported", size="T")
    tips = ("<div class='tip'><b>Oct 23 · 1.82B</b><span class='m'>15 of 24 hours reported</span></div>"
            "<div class='tip'><b>Oct 24 · no report</b><span class='m'>missing, not zero</span></div>"
            "<div class='tip'><b>Oct 26 · 2.00B so far</b><span class='m'>in progress, as of 13:10</span></div>")
    art = board(c + f'<div class="T" style="grid-column:span 1">{tips}</div>', "Bucket states and tooltips",
                style="grid-template-columns:repeat(2,276px)")
    rows = [
        ("<code>complete</code>", "The period has ended", "the number", "Solid", status("decided")),
        ("<code>partial</code>", "The period has not ended", "the number so far", "Hatch and a 1 px outline. On a sparkline, the last segment is dashed and the end dot hollow.", status("decided") + " " + status("proposed") + " style"),
        ("<code>missing</code>", "A period key has no report", "<code>null</code>", "Dotted outline at the baseline, no fill", status("decided") + " " + status("proposed") + " style"),
        ("<code>reported</code> &lt; <code>expected</code>", "Some periods inside the bucket have no report", "the number", "Normal fill. A small dim dot under the bar, on complete buckets only. The tooltip says \"15 of 24 hours reported\".", status("decided") + " no colour; " + status("proposed") + " dot"),
    ]
    detail = (table(["State", "When", "Value", "Drawn as", "Status"], rows)
              + "<p>For a key reported for each event, an empty bucket is 0, because no events means zero. For a key reported per period, an empty bucket is <code>missing</code>.</p>"
              + f"<p>Colour shows status and direction only. Data you can trust less gets quiet styling and a tooltip. {status('proposed')}</p>"
              + "<p>Illustration, not the run: Oct 24 is drawn as missing, and the outage's missed hours are moved to Oct 23. "
                "In the maven-2 run, Oct 24 had about 15 of 24 hours (a 9-hour outage), so it is a complete bar with a dot (sheet 01). "
                "Oct 21 has no dot: <code>expected</code> counts from the run's first report, so a day the run started is not under-reported.</p>")
    body = spec(art, "States", "Windows snap to bucket edges, so <code>partial</code> only means \"not ended yet\".", detail, wide=True)
    return sheet("04", "buckets", "Bucket states", "How a chart shows open, missing and under-reported buckets.", body)


def card_states():
    cards = [
        mc("Host occupancy", "—", foot_r="No data yet"),
        mc("PR → merge, median", "1.6h", compare="No prior data", compare_dim=True, foot_r="n = 4 · as of 13:10 UTC"),
        mc("Testing-worker retry rate", "20%", compare="1 of 5 merged PRs", viz=share(20),
           foot_r="n = 5 · small sample"),
        mc("Tool calls per hour", "1,857", unit="/ hour", foot_l="stale", foot_l_tone="n", foot_r="as of 09:00 UTC"),
        mc("LLM cache hit rate", "—", foot_l="error", foot_l_tone="bad", foot_r="ratio_needs_boolean"),
    ]
    art = board("".join(cards), "Card states · values made up to show each state", style="grid-template-columns:repeat(5,minmax(0,1fr))")
    rows = [
        ("No data", "No facts in the window", "<code>—</code>, \"No data yet\". Never 0.", status("decided") + " (DRAFT 1 and 2)"),
        ("No prior data", "<code>previous.value</code> is null", "Chip hidden. \"No prior data\" in dim text.", status("decided") + " (DRAFT 1 and 2)"),
        ("Small sample", "<code>n</code> under the key's minimum", "Change chip dropped. <code>n</code> in muted text with a tooltip.", status("open") + " muted, or <code>warning</code> as in DRAFT 1"),
        ("Stale", "<code>as_of</code> older than the key's grain allows", "A neutral dashed badge, and the time.", status("proposed")),
        ("Error", "The read refused the card", "The problem code. The other cards still load.", status("decided") + " (DRAFT 2)"),
    ]
    body = (art + table(["State", "When", "Shown as", "Status"], rows))
    return sheet("05", "states", "Card states", "What a Metric card shows when the data is thin, old or absent.", body)


def later():
    rows = [
        (level("M7", True) + " Median", "#9, #13, #14, #23", "\"median\" in the title",
         "A median the automation writes per period. The card shows the latest. Or a mean.", status("open")),
        (level("M8", True) + " Ratio of two keys", "#21, #22", "the true ratio over the window",
         "A percent the automation writes per period", status("proposed") + " defer"),
        (level("M9", True) + " Fixed-range compare", "#9, #13, #19, #21, #22, #28 to #31", "vs era, vs launch, vs a chosen day",
         "vs the previous window", status("proposed") + " defer"),
        (level("M9", True) + " Extra footer stats", "#23 min and max, #19 peak", "computed by the service",
         "footer text from a value the automation writes, or a second card", status("proposed") + " defer"),
    ]
    a = mc("Orchestrator tick cadence, median", "16.0m", compare="41 ticks · slot_policy era", foot_r="min 8.2m · max 30.2m", n=23)
    b = mc("Orchestrator tick cadence, median", "16.0m", compare="41 ticks", foot_r="median the orchestrator writes", n=23)
    art = board(a + b, "#23 as drawn, and in M1", style="grid-template-columns:repeat(2,276px)")
    body = spec(art, "Compromises", "Cards that ask for more than M6 still ship, with these changes.",
                table(["Level", "Cards", "As drawn", "M1 shows", "Status"], rows), wide=True)
    return sheet("06", "later", "Later levels", "What M7 to M9 would add, and what M1 shows until then.", body)


def inventory():
    S = lambda **k: mc(**k)
    cards = [
        S(title="Merged PRs per day · whole run", value="53", unit="Nov 2 · last full day", size="L", n=27,
          viz=bars(MERGED_DAILY, height=150, labels=["Oct 21", "Nov 2"]),
          foot_r="n = 267 · whole period"),
        S(title="Throughput · merged PRs", value=f"{RATE_7D:.1f}", unit="/ day", link=True, n=8,
          viz=spark(MERGED_DAILY[-7:]), foot_l="target 50 / day", foot_l_tone="warn",
          foot_r="last 7 full days", foot_style="padding-top:8px"),
        S(title="PR → merge, median", value="1.6h", link=True, delta="▼ 0.7h · −30.4%", tone="good",
          compare="vs prev 7d · 2.3h", foot_l="target < 4h", foot_l_tone="good", foot_r="n = 20", n=9),
        S(title="Cost per merged PR, tokens", value="39.1M", unit="tok", link=True, delta="▼ 9.1M · −18.9%",
          tone="good", compare="vs prev 7d · 48.2M", foot_l="target < 50M tok", foot_l_tone="good", foot_r="median · n = 20", n=13),
        S(title="Orchestrator tick cadence, median", value="16.0m", compare="41 ticks", foot_r="median the orchestrator writes", n=23),
        S(title="LLM calls per hour", value="1,839", unit="/ hour", link=True, viz=spark(LLM_HOURLY, partial_last=True),
          foot_l="▲ +61.6%", foot_l_tone="info", foot_r="vs prev 24h · 1,138", foot_style="padding-top:8px", n=28),
        S(title="Tool calls per hour", value="1,857", unit="/ hour", link=True, viz=spark(TOOL_HOURLY, partial_last=True),
          foot_l="▲ +61.1%", foot_l_tone="info", foot_r="vs prev 24h · 1,153", foot_style="padding-top:8px", n=29),
        S(title="Tokens per hour", value="145.5M", unit="/ hour", link=True, viz=spark(TOK_HOURLY, partial_last=True),
          foot_l="▲ +71.2%", foot_l_tone="info", foot_r="vs prev 24h · 85.0M", foot_style="padding-top:8px", n=30),
        S(title="Tokens per day", value="2.80B", unit="Oct 25", link=True, size="T", n=31,
          delta="▲ 1.59B · +131%", tone="info", compare="vs prev day · 1.21B",
          viz=bars(TOK_DAILY, states=["complete"] * 5 + ["partial"], reported=[None, None, None, (15, 24), None, (13, 24)],
                   width=244, height=150, labels=["Oct 21", "Oct 26"]),
          foot_r="10.1B total · 5.3 days"),
        S(title="Host occupancy, time-weighted mean", value="7.52", link=True, delta="▲ 0.72 · +11%", tone="good",
          compare="vs prev 7d · 6.80", foot_r="as of 13:10 UTC", n=19),
        S(title="Rework rate · needed a fix round", value="15%", link=True, compare="3 of 20 merged PRs", viz=share(15, "warn"),
          foot_l="target < 10%", foot_l_tone="warn", foot_r="n = 20", n=15),
        S(title="Testing-worker retry rate", value="20%", link=True, compare="4 of 20 merged PRs", viz=share(20, "warn"),
          foot_l="target < 10%", foot_l_tone="warn", foot_r="n = 20", n=25),
        S(title="Cost per merged PR, USD", value="$19.55", compare="39.1M tok × $0.50/M (placeholder)",
          foot_l="illustrative", foot_l_tone="n", foot_r="n = 20", n=14),
        S(title="Merge retry rate", value="12%", link=True, compare="2 of 18 merged PRs", viz=share(12, "good"),
          foot_l="target < 20%", foot_l_tone="good", foot_r="n = 18", n=12),
        S(title="Tool-call error rate", value="7.3%", compare="140,311 calls · whole period", viz=share(7.3, "good"),
          foot_l="target < 10%", foot_l_tone="good", foot_r="percent the automation writes", n=22),
        S(title="LLM cache hit rate", value="95.8%", compare="whole period", viz=share(95.8, "good"),
          foot_l="target > 90%", foot_l_tone="good", foot_r="percent the automation writes", n=21),
    ]
    art = board("".join(cards), "All 16 Metric cards in M1")
    body = ("<p>Every Metric card kept in DRAFT 3, drawn at M1 to M6. Values are the revised page's. "
            "Comparisons against an era or launch become the previous window. "
            "The medians (#9, #13, #23) and the percents (#21, #22) are values the automation writes, because M1 has no median (M7) and no ratio of two keys (M8). "
            "#14's price is a placeholder: self-hosted models have no price, so this sample factory would show $0.</p>" + art)
    return sheet("07", "inventory", "Every Metric card in M1", "16 cards, as they ship in M1.", body)


SHEETS = [("anatomy", "01 Anatomy", anatomy), ("levels", "02 Levels M1–M6", levels), ("options", "03 Dashboard options", options),
          ("buckets", "04 Bucket states", bucket_states), ("states", "05 Card states", card_states),
          ("later", "06 Later levels", later), ("inventory", "07 All Metric cards", inventory)]
