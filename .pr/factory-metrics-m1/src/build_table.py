# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Sheets for the DRAFT 3 Table card (table-card.html)."""
import html

from cards import rows_table, table_card
from kit import board, json_block, level, pin, sheet, spec, status, table

D, P, O = "Declaration", "Dashboard", "Service"

CONV_ROWS = [
    ("maven-3", "#812", "#835", "docs: document extra-enforcer-rules integration", "a0a1e8f", "doc", "12:58"),
    ("maven-3", "#531", "#836", "MNG-8631: honor --offline for extension resolution", "5e1c09a", "qa", "12:55"),
    ("maven-3", "#425", "—", "MNG-8611 Expand: warn on duplicate plugin executions", "34bfa9d", "expansion", "12:52"),
    ("maven-2", "#214", "—", "Expand Maven MNG-7163 aggregating mojo", "fd948b1", "expansion", "12:48"),
    ("maven-2", "#56", "—", "Implement dependency management relocations", "89f14c1", "implementation", "12:48"),
    ("maven-2", "#50", "—", "Fix MNG-5563: enforce allowed parameters", "472aa92", "implementation", "12:48"),
    ("maven-3", "#474", "—", "MNG-8609 Keep dependency exclusions in the consumer POM", "7366469", "implementation", "12:40"),
    ("maven-3", "#510", "#834", "MNG-8620: resolve ${revision} in parent coordinates", "82f2298", "testing", "12:33"),
    ("maven-2", "#355", "—", "MNG-7890 PlexusConfiguration injection", "cb23970", "implementation", "12:21"),
    ("maven-2", "#464", "#723", "MNG-8168: surface extension-loading errors; add invoker-nested extension IT", "40c6ecb", "testing", "12:21"),
    ("maven-3", "#517", "#825", "MNG-8205 Fail fast on unresolvable BOM imports", "3a22c3a", "merge", "12:12"),
    ("maven-3", "#498", "#829", "MNG-8590 Respect <inherited>false</inherited> on reporting plugins", "06fadba", "merge", "11:57"),
]
CONV_COLS = [("Repo", "", "76px"), ("Issue", "", "60px"), ("PR", "", "60px"), ("Title", "", None),
             ("Conv", "", "76px"), ("Worker", "", "116px"), ("Started", "r", "60px")]
WORKERS = [("worker:expansion", 61), ("orchestrator", 41), ("worker:implementation", 47), ("worker:testing", 40),
           ("reviewer", 23), ("worker:merge", 21)]
SPEND = [("qwen · implementation", "13.8M", ""), ("qwen · testing", "6.1M", ""), ("qwen · expansion", "4.9M", ""),
         ("qwen · orchestrator", "4.5M", ""), ("glm (mistagged, n=2)", "2.0M", "watch")]
STAGES = [("Expansion", 11.5), ("Implementation", 36.3), ("Testing", 24.7), ("Merge", 10.0)]
LOAD = [("%user", "1.16%", "1.13x"), ("%system", "0.66%", "1.53x"), ("%iowait", "0.05%", "2.32x"), ("%idle", "95.89%", "—")]


def conv_rows(rows, pin_cell=False):
    out = []
    for i, (repo, issue, pr, title, conv, worker, started) in enumerate(rows):
        link = f'<a href="/conversations/{conv}">{conv}</a>'
        title = html.escape(title) + (" " + pin(4) if pin_cell and i == 0 else "")
        out.append((repo, issue, pr, title, link, worker, started))
    return out


def active(p=None, rows=CONV_ROWS, total=None):
    total = total or len(rows)
    foot_r = f"{len(rows)} of {total} rows · as of 13:10 UTC" if total > len(rows) else "as of 13:10 UTC"
    return table_card("Active conversations", value=str(total), unit="running now · 2 repos · 6 worker types",
                      rows_html=rows_table(CONV_COLS, conv_rows(rows, pin_cell=bool(p))),
                      foot_l="Title is the PR title when a PR exists, else the issue title · newest first",
                      foot_r=foot_r, size="W", n=32, p=p)


def anatomy():
    p = {"title": 1, "value": 2, "unit": 3, "rows": 5, "foot_l": 6, "foot_r": 7}
    art = board(active(p), "Table card · W (4 columns x 3 rows) · 1:1")
    rows = [
        (pin(1), "Title", "<code>display.title</code>, or the card's title override", D + ", " + P, level("T1")),
        (pin(2), "Headline", "A second key's value, or a value computed from a column. Absent: no headline row.", D + ", " + O, level("T2")),
        (pin(3), "Headline text", "<code>display.unit</code>, or text the plugin writes next to the headline", D, level("T2")),
        (pin(4), "Cell", "A plain value, as this title, or <code>{v, f, href}</code>: raw value, display text, link (<code>table.v1</code>). The Conv cells use <code>{v, f, href}</code>.", "Plugin, at write", level("T1")),
        (pin(5), "Columns", "<code>columns[].title</code>. Numbers are right-aligned. The dashboard picks which columns show.", D + ", " + P, level("T1")),
        (pin(6), "Footer note", "<code>display.description</code>", D, level("T1")),
        (pin(7), "Row count, as of", "\"x of y rows\" from <code>total_rows</code>; <code>as_of</code>", O, level("T1")),
    ]
    value = """{ "key": "active_conversations", "type": "json", "shape": "table.v1",
  "value": {
    "columns": [ { "name": "repo",  "title": "Repo",  "type": "string" },
                 { "name": "issue", "title": "Issue", "type": "string" },
                 { "name": "pr",    "title": "PR",    "type": "string" },
                 { "name": "title", "title": "Title", "type": "string" },
                 { "name": "conv",  "title": "Conv",  "type": "string" },
                 { "name": "worker","title": "Worker","type": "string" },
                 { "name": "started","title": "Started","type": "string" } ],
    "rows": [ [ "maven-3", "#812", "#835", "docs: document extra-enforcer-rules integration",
                { "v": "a0a1e8f4", "f": "a0a1e8f", "href": "/conversations/a0a1e8f4" }, "doc", "12:58" ] ],
    "total_rows": 12 } }"""
    body = (f"<p>Every part of the card, switched on. #32 is drawn here. Its data is one <code>table.v1</code> value "
            f"(<a href=\"https://github.com/OpenHands/automation/pull/834\">automation#834</a>): at most 8 columns and 20 rows. {status('proposed')}</p>"
            + art + table(["", "Part", "Reads", "Set by", "Level"], rows) + json_block(value)
            + "<p>In #32, the maven-2 rows are real running conversations from the 13:10 snapshot. The maven-3 rows are made up.</p>")
    return sheet("01", "anatomy", "Card anatomy", "One layout for every Table card: title, optional headline, rows, footer.", body)


def levels():
    out = []
    t1 = table_card("Host CPU / I-O load, time-weighted mean", rows_html=rows_table(
        [("Metric", "", None), ("Mean", "r", "64px"), ("vs prev", "r", "60px")], LOAD), foot_r="as of 13:10 UTC", n=20)
    out.append(spec(board(t1, "T1 · T", style="grid-template-columns:276px"), f"{level('T1')} Rows",
                    "The latest <code>table.v1</code> value. Column titles, numbers right-aligned, display text and links.",
                    table(["Needs", ""], [("Read", "<code>latest</code>: the newest value of the key (<code>/outcomes/values?limit=1</code>). DRAFT 2 finding 3: <code>last</code> is refused on a json key."),
                                          ("Rows", "Up to 20 rows. More rows than fit show \"x of y rows\".")])))
    t2 = table_card("Host CPU / I-O load, time-weighted mean", value="4.11%", unit="non-idle", rows_html=rows_table(
        [("Metric", "", None), ("Mean", "r", "64px"), ("vs prev", "r", "60px")], LOAD),
        foot_r="peak sample 22.8%", n=20)
    out.append(spec(board(t2, "T2 · T", style="grid-template-columns:276px"), f"{level('T2')} Headline",
                    "A headline above the rows. It is its own value, because a headline often cannot be computed from the rows.",
                    table(["Headline from", "Example"], [("A second key", "#20: <code>host_non_idle_pct</code>. #17: 251 conversations, though its rows add up to 233."),
                                                        ("A column: sum", "A total of a numeric column"),
                                                        ("A column: max", "The largest value"),
                                                        ("A column: row with the max", "#18: \"36.3m · implementation\"")])))
    t3 = table_card("Duration by stage, median", value="36.3m", unit="implementation",
                    rows_html=rows_table([("Stage", "", "96px"), ("Duration", "", None)],
                                         [(n, (v, f"{v}m")) for n, v in STAGES], compact=True, bar_col=1), link=True, n=18)
    out.append(spec(board(t3, "T3 · T", style="grid-template-columns:276px"), f"{level('T3')} Compact rows",
                    "Shorter rows, a bar on one numeric column, a flag column, a muted row.",
                    table(["Option", ""], [("Bar column", "Scaled to the column's largest value, as #18. A share of the total, as MC-06, needs the column to sum to the headline."),
                                           ("Flag column", "An enum column drawn as a small dashed badge (#16's \"watch\")"),
                                           ("Muted row", "A row the plugin marks, drawn hatched and dim (#16's mistagged glm row)")])
                    + f"<p>{status('open')} Compact rows as a Table card option (drawn here), or a separate Breakdown type.</p>"))
    out.append(f'<div class="spec" style="grid-template-columns:1fr"><div><h3>{level("T4")} Full width</h3>'
               '<p class="lead">A new size: all 4 columns wide and 3 rows tall, for tables with many columns. '
               'At 2 grid columns, W spans the row. At 1 column it scrolls sideways.</p>'
               + table(["Size", "Span", "Height (px)"], [("S", "1 x 1", "160"), ("T", "1 x 2", "336"), ("L", "2 x 2", "336"), ("W", "4 x 3, the full row", "512")])
               + '</div>' + board(active(), "T4 · W") + '</div>')
    body = (f"<p>The proposed M1 cut is T1 to T4. {status('proposed')} Each artboard is a card from the revised dashboard, with its badge number.</p>"
            + "".join(out))
    return sheet("02", "levels", "Levels T1 to T4", "What each level adds, drawn on a real card.", body)


def one_table():
    cols = [("worker", "Worker", "string"), ("conversations", "Conversations", "number"), ("tokens_med", "Tokens (med.)", "number"),
            ("duration_med", "Duration (med.)", "number"), ("flag", "Flag", "string")]
    data = [("worker:implementation", 47, "13.8M", "36.3m", ""), ("worker:testing", 40, "6.1M", "24.7m", ""),
            ("worker:expansion", 61, "4.9M", "11.5m", ""), ("orchestrator", 41, "4.5M", "—", ""),
            ("worker:merge", 21, "—", "10.0m", ""), ("glm (mistagged)", 2, "2.0M", "—", "watch")]
    a = table_card("Spend by worker type", value="33.3M", unit="median / issue", link=True, n=16,
                   rows_html=rows_table([("Worker", "", None), ("Tokens", "r", "56px"), ("", "", "48px")],
                                        [(r[0], r[2], r[4]) for r in data], compact=True, flag_col=2, muted=(5,)))
    b = table_card("Conversations by worker type", value="251", unit="whole period", link=True, n=17,
                   rows_html=rows_table([("Worker", "", None), ("Conv", "r", "56px")],
                                        sorted([(r[0], r[1]) for r in data[:5]] + [("reviewer", 23)], key=lambda x: -x[1]), compact=True))
    c = table_card("Duration by stage, median", value="36.3m", unit="implementation", link=True, n=18,
                   rows_html=rows_table([("Stage", "", "96px"), ("Duration", "", None)],
                                        [(n, (v, f"{v}m")) for n, v in STAGES], compact=True, bar_col=1))
    art = board(a + b + c, "One table, three saved views", style="grid-template-columns:repeat(3,276px)")
    rows = [("#16", "Worker, Tokens, Flag", "—", "Flag column, muted row", "<code>tokens_per_issue_med</code> (second key)"),
            ("#17", "Worker, Conversations", "—", "Sorted largest first", "<code>conversations</code> (second key)"),
            ("#18", "Stage, Duration", "Duration", "—", "Row with the max of Duration")]
    schema = """{ "key": "worker_stats", "type": "json", "shape": "table.v1", "reporting": "periods", "grain": "day",
  "columns": [""" + ",\n              ".join(f'{{ "name": "{n}", "title": "{t}", "type": "{ty}" }}' for n, t, ty in cols) + " ] }"
    body = (f"<p>#16, #17 and #18 can read one table the automation writes once a day. Each card is a saved view: which columns, which column has a bar, and which headline. "
            f"Five columns fit the 8-column limit. {status('proposed')}</p>"
            + art + table(["Card", "Columns shown", "Bar column", "Row options", "Headline"], rows) + json_block(schema)
            + "<p>#18's stages and #16's worker types are both the worker tag. One table works only if both cards group by the same tag. "
              "The reviewer row is in #17 only, because the run's reports give no tokens or duration for it.</p>")
    return sheet("03", "views", "Dashboard options", "How one table becomes several cards on the dashboard.", body)


def options_list():
    rows = [
        ("Size", "T, L, W", "W only for wide tables. S is too small for rows.", status("proposed")),
        ("Columns shown", "Any of the key's columns, in any order", "Default: all, in the key's order", status("proposed")),
        ("Rows shown", "Up to the size's room; the footer says \"x of y rows\"", "T: about 8 compact rows. W: 12 rows.", status("proposed")),
        ("Sort", "The plugin's order, or by one column", "#17 should sort largest first", status("proposed")),
        ("Bar column", "None, or one numeric column", "Scaled to the column's largest value", status("proposed")),
        ("Headline", "None, a second key, or from a column (sum, max, row with the max)", "The declaration names the second key", status("proposed")),
        ("Title", "Default from the declaration, or an override", "", status("proposed")),
        ("Window", "Not used. A Table card shows the latest value.", "No history in M1: no compare, no change per row", status("proposed")),
    ]
    states = [
        ("No data", "The key has no value yet", "\"No data yet\". No rows."),
        ("Stale", "<code>as_of</code> older than the key's grain allows", "A neutral dashed badge, and the time"),
        ("Empty table", "The value has zero rows", "\"No rows\". The headline still shows."),
        ("Error", "The read refused the card", "The problem code. The other cards still load."),
    ]
    body = (table(["Option", "Values", "Notes", "Status"], rows)
            + "<h3 style='margin:18px 0 6px;font-size:15px'>States</h3>" + table(["State", "When", "Shown as"], states))
    return sheet("04", "options", "Options and states", "What the dashboard saves for a Table card, and what the card shows when data is absent.", body)


def inventory():
    t16 = table_card("Spend by worker type", value="33.3M", unit="median / issue", link=True, n=16,
                     rows_html=rows_table([("Source", "", None), ("Tokens", "r", "56px"), ("", "", "48px")],
                                          SPEND, compact=True, flag_col=2, muted=(4,)))
    t17 = table_card("Conversations by worker type", value="251", unit="whole period", link=True, n=17,
                     rows_html=rows_table([("Worker", "", None), ("Conv", "r", "56px")],
                                          sorted(WORKERS, key=lambda r: -r[1]), compact=True))
    t18 = table_card("Duration by stage, median", value="36.3m", unit="implementation", link=True, n=18,
                     rows_html=rows_table([("Stage", "", "96px"), ("Duration", "", None)],
                                          [(n, (v, f"{v}m")) for n, v in STAGES], compact=True, bar_col=1))
    t20 = table_card("Host CPU / I-O load, time-weighted mean", value="4.11%", unit="non-idle",
                     rows_html=rows_table([("Metric", "", None), ("Mean", "r", "64px"), ("vs prev", "r", "60px")], LOAD),
                     foot_r="peak sample 22.8%", n=20)
    art = board(active() + t16 + t17 + t18 + t20, "All 5 Table cards in M1")
    body = ("<p>Every Table card kept in DRAFT 3, drawn at T1 to T4. Fixes from the revised page: #17 is sorted largest first, "
            "#18 drops the empty p90 column, and #20's footer fits. #16 and #18 keep their medians: the automation computes the rows itself, "
            "so a Table card needs no median aggregation (M7).</p>" + art)
    return sheet("05", "inventory", "Every Table card in M1", "5 cards, as they ship in M1.", body)


SHEETS = [("anatomy", "01 Anatomy", anatomy), ("levels", "02 Levels T1–T4", levels), ("views", "03 Dashboard options", one_table),
          ("options", "04 Options and states", options_list), ("inventory", "05 All Table cards", inventory)]
