#!/usr/bin/env python3
# DRAFT 1: see ../../DRAFTS.md for how the drafts differ.
"""Builds the revised Factory dashboard draft (experiment-dashboard-revised.html).

A working copy of experiment-dashboard.html for deciding which cards stay.
Shares CSS and card helpers with build.py; the cards themselves are copied
here so this draft can diverge from the original.

Badges carry each card's number from the original page (data-n), not a
running count, so "#13" means the same card on both pages. New cards
start at 28.

Usage: python3 .pr/factory-metrics/src/experiment-dashboard/build_revised.py
Writes: .pr/factory-metrics/experiment-dashboard-revised.html
"""
import html
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build import CSS, card, spark_date_labels
from gen_spark import spark_svg, bars_svg

EXTRA_CSS = """
.mc::after{content:attr(data-n)}
.sectionhead .cap b{color:var(--content);font-weight:600}
.removed{color:var(--dim);font-size:12.5px;margin:-24px 0 36px}
.draft-badge{position:fixed;top:12px;right:16px;z-index:1000;padding:6px 12px;border-radius:6px;font:700 13px/1 ui-sans-serif,system-ui,sans-serif;letter-spacing:.08em;color:#fff;box-shadow:0 1px 3px rgba(0,0,0,.3)}.draft-badge a{color:inherit;text-decoration:none}.draft-badge.d1{background:#6b7280}.draft-badge.d2{background:#2563eb}.draft-badge.below-topbar{top:72px}
.W{grid-column:1 / -1;grid-row:span 3}
.convtbl{width:100%;border-collapse:collapse;table-layout:fixed;font-size:12px;font-variant-numeric:tabular-nums}
.convtbl th{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:500;text-align:left;padding:0 8px 6px 0;border-bottom:1px solid var(--border-subtle)}
.convtbl td{padding:0 8px 0 0;height:29px;border-bottom:1px solid var(--border-subtle);color:var(--content);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.convtbl tr:last-child td{border-bottom:0}
.convtbl td.dim{color:var(--dim)}
.convtbl td.r,.convtbl th.r{text-align:right;padding-right:0}
.convtbl a{font-family:var(--mono);color:var(--info-fg);text-decoration:none}
.convtbl a:hover{text-decoration:underline}
"""


def num(html, n):
    return html.replace('<div class="mc', f'<div data-n="{n}" class="mc', 1)


def section(title, cap, cards):
    return (f'<div class="sectionhead"><h2>{title} <span class="cap">{cap}</span></h2></div>'
            f'<div class="grid" style="grid-auto-flow:row dense">{"".join(cards)}</div>')


def keep_cards():
    L1 = [14,18,16,21,19,24,22,26,23,27,29,31,33,36,34,38,41,39,43,46,44,48,51,49,53,56,58,61,64,67,70]
    s_throughput = spark_svg(L1, aria="Merged PRs/day, 31 days, Sep 26 to Oct 26")
    c = {}
    c[8] = card(
        "Throughput — merged PRs / day", "70", link=True,
        delta="▲ 6 · +9.4%", delta_tone="good", compare="vs prev 7d · 64",
        viz=f'<div class="viz">{s_throughput}{spark_date_labels("Sep 26", "Oct 26")}</div>',
        foot_badge="target 50 / day", foot_badge_tone="good",
        foot_meta="n = 70 · as of 13:10 UTC", size="S")
    c[9] = card(
        "PR → merge, median", "1.6h", link=True,
        delta="▼ 0.7h · −30.4%", delta_tone="good", compare="vs prev era · 2.3h",
        foot_badge="target &lt; 4h", foot_badge_tone="good",
        foot_meta="n = 20 · as of 13:10 UTC", size="S")
    c[13] = card(
        "Cost per merged PR", "39.1M<small style='font-size:13px'> tok</small>", link=True,
        delta="▼ 9.1M · −18.9%", delta_tone="good", compare="vs prev era · 48.2M",
        foot_badge="target &lt; 50M tok", foot_badge_tone="good",
        foot_meta="median · n = 20", size="S")
    c[23] = card(
        "Orchestrator tick cadence, median", "16.0m", link=False,
        compare="41 ticks · slot_policy era",
        foot_badge="", foot_meta="min 8.2m · max 30.2m", size="S")

    bcols = "grid-template-columns:minmax(0,1fr) 56px 54px"
    rows_html = f'<div class="brow" style="{bcols};font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);min-height:20px"><span>Source</span><span style="text-align:right">tok (med.)</span><span></span></div>'
    for label, val, flag, hatch in [
        ("qwen · implementation", "13.8M", "", False),
        ("qwen · testing", "6.1M", "", False),
        ("qwen · expansion", "4.9M", "", False),
        ("qwen · orchestrator", "4.5M", "", False),
        ("glm (mistagged, n=2)", "2.0M", "watch", True),
    ]:
        cls = "brow hatch" if hatch else "brow"
        flagtag = f'<span class="b n">{flag}</span>' if flag else ''
        rows_html += f'<div class="{cls}" style="{bcols}"><span class="l">{label}</span><span class="r">{val}</span><span>{flagtag}</span></div>'
    c[16] = (f'<div class="T"><div class="mc link" style="height:100%"><div class="t"><span class="tx">Spend by pipeline / worker type</span></div>'
             f'<div class="v">33.3M<small>total tok, median per issue</small><span class="chev">›</span></div>'
             f'<div class="viz" style="margin-top:10px;display:grid;flex:1">{rows_html}</div></div></div>')

    c[17] = card(
        "Conversations by worker type", "251", link=True,
        compare="window total, slot_policy era",
        viz='<div class="viz" style="margin-top:8px;display:grid">' +
            ''.join(f'<div class="brow" style="grid-template-columns:minmax(0,1fr) 56px"><span class="l">{n}</span><span class="r">{v}</span></div>'
                    for n, v in [("worker:expansion","61"),("worker:implementation","47"),("worker:testing","40"),("reviewer","23"),("worker:merge","21"),("orchestrator","41")]) +
            '</div>',
        size="T")

    tb_rows = [("Expansion", 11.5, "11.5m / —"), ("Implementation", 36.3, "36.3m / —"),
               ("Testing", 24.7, "24.7m / —"), ("Merge", 10.0, "10.0m / —")]
    max_v = max(v for _, v, _ in tb_rows)
    tb_html = '<div class="tbrow" style="color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;min-height:20px"><span>Stage</span><span>median duration</span><span style="text-align:right">value</span></div>'
    for name, v, txt in tb_rows:
        tb_html += f'<div class="tbrow"><span class="l">{name}</span><div class="trk"><i style="width:{v / max_v * 100:.0f}%;background:color-mix(in srgb,var(--primary) 75%,transparent)"></i></div><span class="r">{txt}</span></div>'
    c[18] = f'<div class="T"><div class="mc link" style="height:100%"><div class="t"><span class="tx">Worker duration by stage · median</span></div><div class="v">36.3m<small>longest stage: implementation</small><span class="chev">›</span></div><div class="viz" style="margin-top:10px;display:grid">{tb_html}</div></div></div>'

    s_bars = bars_svg([9,11,8,13,11,16,14,21,19,27,33,53], labels=["Oct 21", "Nov 2"])
    c[27] = f'<div class="L"><div class="mc" style="height:100%"><div class="t"><span class="tx">Merged PRs per day · whole experiment</span></div><div class="v">53<small>last day · 12 days shown</small></div><div class="viz" style="margin-top:8px">{s_bars}</div><div class="foot"><span class="m"><span style="display:inline-block;width:14px;border-top:1px dashed var(--dim);vertical-align:middle;margin-right:4px"></span>regime boundaries omitted for clarity</span><span class="m">n = 267 · whole period</span></div></div></div>'

    return [num(c[n], n) for n in (27, 8, 9, 13, 23, 16, 17, 18)]


def new_cards():
    # Hourly series: last 24 full UTC hours, 2026-10-25 14:00 → 2026-10-26 13:00.
    # Headline rates: occupancy-policy regime (10-26 01:28 → 14:07, 12.7h) vs
    # tick-lock regime before it. Source: METRICS.md "New cards".
    llm_h = [2062,1704,1554,1936,1743,1350,1309,1492,1319,1346,1311,1447,1918,2079,1431,1277,1541,1721,1907,2065,1715,1957,2358,2282]
    tool_h = [2059,1740,1581,1965,1744,1366,1307,1523,1352,1342,1295,1466,1928,2166,1432,1334,1529,1727,1904,2069,1726,1989,2375,2286]
    tok_h = [180.3,110.8,126.4,147.1,160.3,98.6,89.1,123.0,107.0,101.9,100.7,108.3,152.0,161.3,103.7,87.4,116.9,133.3,160.1,145.1,135.5,169.7,191.9,203.4]
    def hourly(title, value, delta, prev, series, aria):
        # S rows are 160px: no .dl row, so the sparkline fits; the delta moves to the foot.
        return card(title, value, link=True,
                    viz=f'<div class="viz" style="margin-top:8px">{spark_svg(series, aria=aria)}</div>',
                    foot_badge=delta, foot_badge_tone="info",
                    foot_meta=f"vs {prev} · spark: last 24h", size="S").replace(
                        '<div class="foot">', '<div class="foot" style="padding-top:8px">')

    c28 = hourly("LLM calls per hour", "1,839", "▲ +61.6%", "1,138",
                 llm_h, "LLM calls per hour, last 24 full hours")
    c29 = hourly("Tool calls per hour", "1,857", "▲ +61.1%", "1,153",
                 tool_h, "Tool calls per hour, last 24 full hours")
    c30 = hourly("Tokens per hour", "145.5M", "▲ +71.2%", "85.0M",
                 tok_h, "Tokens per hour, last 24 full hours")

    days = [0.85, 1.41, 1.82, 1.21, 2.80, 2.00]
    d_bars = bars_svg(days, width=244, height=150, labels=["Oct 21", "Oct 26"])
    c31 = ('<div class="T"><div class="mc link" style="height:100%"><div class="t"><span class="tx">Tokens per day</span></div>'
           '<div class="v">2.80B<small>Oct 25 · last full UTC day</small><span class="chev">›</span></div>'
           '<div class="dl"><span class="b info">▲ 0.98B · +53.8%</span><span class="m">vs Oct 23 · 1.82B</span></div>'
           f'<div class="viz" style="margin-top:12px">{d_bars}</div>'
           '<div class="m" style="margin-top:6px">Oct 21 and 26 are partial days. Oct 24 had a ~9h outage.</div>'
           '<div class="foot"><span class="b">99.7% prompt</span><span class="m">10.1B total · 5.3 days</span></div></div></div>')

    return [num(c28, 28), num(c29, 29), num(c30, 30), num(c31, 31)]


CONV_ROWS = [
    # repo, issue, pr, title, full conversation id, worker type, started (UTC)
    ("maven-3", 812, 835, "docs: document extra-enforcer-rules integration", "a0a1e8f4", "doc", "12:58"),
    ("maven-3", 531, 836, "MNG-8631: honor --offline for extension resolution", "5e1c09ad", "qa", "12:55"),
    ("maven-3", 425, None, "MNG-8611 Expand: warn on duplicate plugin executions", "34bfa9d1", "expansion", "12:52"),
    ("maven-2", 214, None, "Expand Maven MNG-7163 aggregating mojo", "fd948b16f1d44e00be0ed4363cd1e217", "expansion", "12:48"),
    ("maven-2", 56, None, "Implement dependency management relocations", "89f14c13ab3047f2a81b6a110fb287d4", "implementation", "12:48"),
    ("maven-2", 50, None, "Fix MNG-5563: enforce allowed parameters", "472aa925ff9345a4be95d48628157939", "implementation", "12:48"),
    ("maven-3", 474, None, "MNG-8609 Keep dependency exclusions in the consumer POM", "73664697", "implementation", "12:40"),
    ("maven-3", 510, 834, "MNG-8620: resolve ${revision} in parent coordinates", "82f2298b", "testing", "12:33"),
    ("maven-2", 355, None, "MNG-7890 PlexusConfiguration injection", "cb23970c0af340aba30cfa116299295b", "implementation", "12:21"),
    ("maven-2", 464, 723, "MNG-8168: surface extension-loading errors; add invoker-nested extension IT", "40c6ecb2c10b4e8d83d5b36a68b2f8da", "testing", "12:21"),
    ("maven-3", 517, 825, "MNG-8205 Fail fast on unresolvable BOM imports", "3a22c3a5", "merge", "12:12"),
    ("maven-3", 498, 829, "MNG-8590 Respect <inherited>false</inherited> on reporting plugins", "06fadba8", "merge", "11:57"),
]


def active_conversations_card():
    head = ('<tr><th style="width:76px">Repo</th><th style="width:60px">Issue</th><th style="width:60px">PR</th>'
            '<th>Title</th><th style="width:76px">Conv</th><th style="width:116px">Worker</th>'
            '<th class="r" style="width:60px">Started</th></tr>')
    body = ""
    for repo, issue, pr, title, conv, worker, started in CONV_ROWS:
        pr_cell = f"<td>#{pr}</td>" if pr else '<td class="dim">—</td>'
        title = html.escape(title)
        body += (f'<tr><td>{repo}</td><td>#{issue}</td>{pr_cell}<td title="{title}">{title}</td>'
                 f'<td><a href="/conversations/{conv}">{conv[:7]}</a></td><td>{worker}</td>'
                 f'<td class="r">{started}</td></tr>')
    repos = len({r[0] for r in CONV_ROWS})
    workers = len({r[5] for r in CONV_ROWS})
    return num(
        '<div class="W"><div class="mc" style="height:100%"><div class="t"><span class="tx">Active conversations</span></div>'
        f'<div class="v">{len(CONV_ROWS)}<small>running now · {repos} repos · {workers} worker types</small></div>'
        f'<div class="viz" style="margin-top:10px"><table class="convtbl"><thead>{head}</thead><tbody>{body}</tbody></table></div>'
        '<div class="foot"><span class="m">Title is the PR title when a PR exists, else the issue title · newest first</span>'
        '<span class="m">as of 13:10 UTC</span></div></div></div>', 32)


def discussion_cards():
    c = {}
    c[11] = card(
        "Real-work share of merged PRs", "82.7%", link=True,
        compare="91 of 110 merged PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i style="width:82.7%"></i></div></div>',
        foot_badge="10.9% Dependabot · 6.4% self-config", foot_badge_tone="",
        foot_meta="n = 110 · whole period", size="S")
    c[14] = card(
        "Cost per merged PR (USD)", f"${39.1 * 0.50:.2f}", link=False,
        compare="39.1M tok × $0.50/M tok (placeholder rate)",
        foot_badge="illus. — no real $/tok for self-hosted qwen/glm", foot_badge_tone="n",
        foot_meta="n = 20 · hypothetical", size="S")
    c[15] = card(
        "Rework rate — needed a fix round", "15%", link=True,
        compare="3 of 20 merged, issue-linked PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="warn" style="width:15%"></i></div></div>',
        foot_badge="target &lt; 10%", foot_badge_tone="warn",
        foot_meta="n = 20 · as of 13:10 UTC", size="S")
    c[19] = card(
        "Host occupancy, time-weighted mean", "7.52", link=True,
        delta="▲ 0.72 · +11%", delta_tone="good", compare="vs prev era · 6.80",
        foot_badge="peak 17, flat", foot_badge_tone="",
        foot_meta="as of 13:10 UTC", size="S")
    c[25] = card(
        "Testing-worker crash/stall retry rate", "20%", link=True,
        compare="4 of 20 merged, issue-linked PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="warn" style="width:20%"></i></div></div>',
        foot_badge="target &lt; 10%", foot_badge_tone="warn",
        foot_meta="n = 20 · as of 13:10 UTC", size="S")
    return [num(c[n], n) for n in (11, 14, 15, 19, 25)]


def undecided_cards():
    c = {}
    c[4] = card("Conversations this era", "251", link=False, foot_meta="slot_policy era · 11.1h window", size="S")
    c[10] = card(
        "Review coverage", "95%", link=True,
        delta="▲ 8.5 pp", delta_tone="good", compare="19 of 20 merged PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:95%"></i></div></div>',
        foot_badge="target &gt; 90%", foot_badge_tone="good",
        foot_meta="n = 20 · as of 13:10 UTC", size="S")
    c[12] = card(
        "Merge retry rate", "12%", link=True,
        delta="▼ 38 pp", delta_tone="good", compare="vs 50% (glm, mistagged, n=2)",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:12%"></i></div></div>',
        foot_badge="target &lt; 20%", foot_badge_tone="good",
        foot_meta="n = 18 PRs · 13:10 UTC", size="S")

    lcols = "grid-template-columns:minmax(0,1fr) 56px 1fr"
    load_html = f'<div class="brow" style="{lcols};font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);min-height:20px"><span>Metric</span><span style="text-align:right">time-wtd mean</span><span></span></div>'
    for name, val, note in [("%user", "1.16%", "1.13x vs prev era"), ("%system", "0.66%", "1.53x vs prev era"),
                            ("%iowait", "0.05%", "2.32x vs prev era"), ("%idle", "95.89%", "—")]:
        load_html += f'<div class="brow" style="{lcols}"><span class="l">{name}</span><span class="r">{val}</span><span class="m">{note}</span></div>'
    c[20] = f'<div class="T"><div class="mc" style="height:100%"><div class="t"><span class="tx">Host CPU / I-O load, time-weighted mean</span></div><div class="v">4.11%<small>non-idle (user+sys+iowait+steal)</small></div><div class="viz" style="margin-top:10px;display:grid">{load_html}</div><div class="foot"><span class="m">peak single-sample non-idle 22.8%, not saturated</span></div></div></div>'

    c[21] = card(
        "LLM cache hit rate", "95.8%", link=False,
        delta="▲ 0.6 pp", delta_tone="good", compare="vs launch · 95.2%",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:95.8%"></i></div></div>',
        foot_badge="target &gt; 90%", foot_badge_tone="good",
        foot_meta="aggregate, occupancy regime", size="S")
    c[22] = card(
        "Tool-call error rate", "7.3%", link=False,
        delta="▼ 1.5 pp", delta_tone="good", compare="vs launch · 8.8%",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:7.3%"></i></div></div>',
        foot_badge="target &lt; 10%", foot_badge_tone="good",
        foot_meta="140,311 calls scoped · whole period", size="S")
    c[24] = card(
        "KV-cache budget in use (replica)", "612K<small style='font-size:13px'> / 786K tok</small>", link=True,
        viz='<div class="viz" style="margin-top:12px"><div class="track lg"><i class="warn" style="width:78%"></i><u style="left:80%"></u><u style="left:100%;background:var(--danger)"></u></div></div>',
        foot_badge="78% · warn at 80%", foot_badge_tone="warn",
        foot_meta="live KV tokens, this engine", size="S")
    return [num(c[n], n) for n in (20, 4, 10, 12, 21, 22, 24)]


def main():
    body = (
        section("Keep", "high value · <b>#8 #9 #13 #16 #17 #18 #23 #27</b>", keep_cards())
        + section("New", "<b>#28–#32</b> · #32 uses a new full-width size, 4 columns × 3 rows", [active_conversations_card()] + new_cards())
        + section("For discussion", "<b>#11 #14 #15 #19 #25</b>", discussion_cards())
        + section("Not yet decided", "not mentioned yet · <b>#4 #10 #12 #20 #21 #22 #24</b>", undecided_cards())
        + '<div class="removed">Removed from the original: #1–#3 (goal band), #5, #6, #7, #26.</div>'
    )

    html = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>sample-dark-factory · Overview (revised draft)</title>
<style>{CSS}{EXTRA_CSS}</style>
</head>
<body>
<div class="draft-badge d1 below-topbar"><a href="DRAFTS.md" title="What changed between DRAFT 1 and DRAFT 2">DRAFT 1</a></div>
<div class="topbar">
  <div class="brand">sample-dark-factory <span>Platform team · OpenHands-Collab/maven-2</span></div>
  <nav><a class="on">Overview</a><a>Automations</a><a>Worklogs</a></nav>
  <button class="btn">+ Add card</button>
</div>
<main>
  <div class="pagehead">
    <div>
      <div class="kicker">Factory dashboard · revised draft</div>
      <h1>Overview</h1>
    </div>
  </div>

  {body}

  <div class="srcnote">
    <b>What this is.</b> A working copy of <code>experiment-dashboard.html</code> for choosing which cards stay.
    Badge numbers are the card's number on the original page, so a number means the same card on both;
    new cards start at #28. Sections are a sorting aid, not a proposed page layout.
    In #32, the maven-2 rows are real running conversations from the 13:10 snapshot; the maven-3 rows are made up.
    <b>The numbers are real</b>, from the same <code>maven-2</code> run; the four new cards are computed from
    the run's call-level datasets. See <code>src/experiment-dashboard/METRICS.md</code> for provenance.
  </div>
</main>
</body>
</html>"""

    out = pathlib.Path(__file__).resolve().parent.parent.parent / "experiment-dashboard-revised.html"
    out.write_text(html)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
