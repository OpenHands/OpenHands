#!/usr/bin/env python3
# DRAFT 1: see ../../DRAFTS.md for how the drafts differ.
"""Builds the illustrative Factory dashboard mockup (dashboard.html).

Reuses the .mc card component CSS/structure and the S/T/L grid from
OpenHands/OpenHands PR #20068 (.pr/factory-metrics/index.html, sheets 02-05;
card-sizes.html sheet 2-4). Color tokens below are NOT the PR sheet's own
palette (that sheet's :root uses the --cool-grey-* values hardcoded as
src/index.css's pre-theme fallback, which is actually the "OpenHands-DeepSea"
color theme — blue-tinted greys). The shipped app's default color theme is
"OpenHands-Neutral" (src/themes/color-theme/definitions/openhands-neutral.ts
-> palettes/neutral.ts), a true achromatic grey scale, which is what these
tokens are pinned to instead so the mockup matches what a user actually sees.
No script ships in the output file: sparklines/bars are pre-rendered SVG,
same approach the PR's own build.py uses for index.html.

Usage: python3 .pr/factory-metrics/src/experiment-dashboard/build.py
Writes: .pr/factory-metrics/experiment-dashboard.html
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gen_spark import spark_svg, bars_svg

def spark_date_labels(left, right):
    """Left/right date labels below a sparkline, same left-edge/right-edge
    pattern as bars_svg's labels= (sheet 09's x-axis), so a sparkline's
    window reads at a glance instead of only in the 'vs prev' text."""
    return (f'<div style="display:flex;justify-content:space-between;margin-top:2px">'
            f'<span class="m">{left}</span><span class="m">{right}</span></div>')

CSS = """
:root{
  /* OpenHands-Neutral scale (src/themes/color-theme/palettes/neutral.ts) */
  --cg50:#F7F7F7; --cg100:#ECECEC; --cg200:#DCDCDC; --cg300:#BEBEBE; --cg400:#979797;
  --cg500:#737373; --cg600:#565656; --cg700:#404040; --cg800:#313131; --cg900:#282828;
  --cg925:#202020; --cg950:#181818; --cg975:#101010;

  --base:var(--cg950); --base2:var(--cg925); --raised:var(--cg900); --border:var(--cg700); --border-subtle:var(--cg800);
  --content:var(--cg100); --muted:var(--cg400); --dim:var(--cg500); --primary:#fff;
  --success:#a5e75e; --warning:#c9b974; --danger:#e76a5e; --info:#2b7fff;
  --success-soft:color-mix(in srgb,var(--success) 10%,transparent); --success-fg:color-mix(in srgb,var(--success) 55%,#fff);
  --warning-soft:color-mix(in srgb,var(--warning) 10%,transparent); --warning-fg:color-mix(in srgb,var(--warning) 55%,#fff);
  --danger-soft:color-mix(in srgb,var(--danger) 10%,transparent);  --danger-fg:color-mix(in srgb,var(--danger) 55%,#fff);
  --info-soft:color-mix(in srgb,var(--info) 10%,transparent);      --info-fg:color-mix(in srgb,var(--info) 55%,#fff);
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;
  --r:160px; --g:16px; --col:276px;
}
*{box-sizing:border-box}
body{margin:0;background:var(--base);color:var(--content);font:14px/1.5 var(--sans)}
code{font-family:var(--mono);background:var(--raised);padding:0 4px;border-radius:4px;font-size:.85em;color:var(--muted)}
a{color:var(--content);text-decoration:underline}

.topbar{display:flex;align-items:center;gap:16px;padding:0 24px;height:56px;border-bottom:1px solid var(--border-subtle);background:var(--base2)}
.topbar .brand{font-weight:600;font-size:15px}
.topbar .brand span{color:var(--dim);font-weight:400;font-size:12px;margin-left:8px}
.topbar nav{display:flex;gap:4px;margin-left:24px}
.topbar nav a{color:var(--muted);text-decoration:none;font-size:13px;padding:6px 12px;border-radius:6px}
.topbar nav a.on{color:var(--content);background:var(--raised)}
.topbar .btn{margin-left:auto;background:var(--primary);color:var(--cg950);border-radius:6px;padding:7px 14px;font-weight:600;font-size:13px;border:none;cursor:pointer}

main{max-width:1232px;margin:0 auto;padding:28px 24px 80px}
.pagehead{display:flex;align-items:baseline;gap:10px;margin-bottom:4px}
.pagehead .kicker{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600}
.pagehead h1{font-size:24px;margin:2px 0 18px;font-weight:600}

/* Goal card strip (unchanged from the existing prototype — not a metric card) */
.goal{background:var(--base2);border:1px solid var(--border-subtle);border-radius:12px;padding:16px;display:grid;grid-template-columns:1.4fr 2fr;gap:20px;margin-bottom:16px}
.goal .lbl{font-size:11px;text-transform:uppercase;letter-spacing:.08em;font-weight:600;color:var(--muted)}
.goal .txt{margin-top:4px;font-size:14px;line-height:21px;color:var(--content)}
.goal .kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}

/* Flow row (existing FlowStats shape — plain numbers, not metric cards) */
.flow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-bottom:28px}

.sectionhead{display:flex;align-items:center;justify-content:space-between;margin:8px 0 12px}
.sectionhead .tabs{display:flex;gap:4px}
.sectionhead .tabs span{padding:4px 10px;border-radius:6px;font-size:12.5px;color:var(--muted)}
.sectionhead .tabs span.on{background:var(--raised);color:var(--content)}
.sectionhead select{background:var(--raised);color:var(--content);border:1px solid var(--border-subtle);border-radius:6px;padding:4px 10px;font-size:12.5px}
.sectionhead h2{font-size:15px;font-weight:600;margin:0}
.sectionhead .cap{color:var(--muted);font-weight:400;font-size:12.5px;margin-left:8px}

.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));grid-auto-rows:var(--r);gap:var(--g);margin-bottom:36px}
.S{grid-column:span 1;grid-row:span 1}
.T{grid-column:span 1;grid-row:span 2}
.L{grid-column:span 2;grid-row:span 2}

/* ---- metric card component, verbatim from the PR's sheet 02-05 CSS ---- */
.mc{position:relative;background:var(--base);border:1px solid var(--border);border-radius:12px;padding:16px;color:var(--content);font:400 13px/16px var(--sans);min-width:0;text-align:left;height:100%;overflow:hidden;display:flex;flex-direction:column}
.mc.link{cursor:pointer}
.mc.link:hover{border-color:color-mix(in srgb,var(--primary) 30%,transparent);background:color-mix(in srgb,var(--raised) 40%,transparent)}
.mc .t{font-size:13px;line-height:16px;font-weight:500;color:var(--muted);display:flex;align-items:center;gap:6px;min-width:0}
.mc .t span.tx{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0}
.mc .v{margin-top:4px;font-size:30px;line-height:36px;font-weight:600;letter-spacing:-.025em;font-variant-numeric:tabular-nums;color:var(--content);display:flex;align-items:baseline;gap:8px}
.mc .v small{font-size:13px;line-height:16px;font-weight:500;letter-spacing:0;color:var(--muted)}
.mc .v .chev{margin-left:auto;color:var(--dim);font-size:18px;font-weight:400}
.mc .dl{margin-top:4px;display:flex;align-items:center;gap:8px;min-height:20px;flex-wrap:wrap}
.mc .m{font-size:11px;line-height:14px;color:var(--muted)}
.mc .viz{margin-top:12px;min-height:0;overflow:hidden}
.mc .foot{margin-top:auto;padding-top:12px;display:flex;align-items:center;justify-content:space-between;gap:8px;min-height:18px}
.mc .foot .m{white-space:nowrap}
.mc.s{border-radius:8px;padding:8px 12px}
.mc.s .t{font-size:11px}
.mc.s .v{font-size:20px;line-height:28px;margin-top:0;justify-content:space-between}
.mc.s .foot{margin-top:4px;min-height:0}
.b{display:inline-flex;align-items:center;gap:4px;padding:2px 6px;border-radius:4px;font-size:11px;line-height:16px;font-weight:500;white-space:nowrap;background:var(--raised);color:var(--muted)}
.b.good{background:var(--success-soft);color:var(--success-fg)}
.b.warn{background:var(--warning-soft);color:var(--warning-fg)}
.b.bad{background:var(--danger-soft);color:var(--danger-fg)}
.b.info{background:var(--info-soft);color:var(--info-fg)}
.b.n{background:transparent;border:1px dashed var(--border);color:var(--muted)}
svg.spark{display:block;width:100%;height:32px;color:var(--primary);overflow:visible}
.track{height:6px;border-radius:3px;background:var(--raised);position:relative}
.track>i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:color-mix(in srgb,var(--primary) 75%,transparent)}
.track>i.good{background:var(--success)}.track>i.warn{background:var(--warning)}.track>i.bad{background:var(--danger)}
.track>u{position:absolute;top:-3px;bottom:-3px;width:1px;background:var(--dim)}
.track.lg{height:8px;border-radius:4px}
.brow{display:grid;gap:10px;align-items:center;min-height:30px;border-bottom:1px solid var(--border-subtle)}
.brow:last-child{border-bottom:0}
.brow .l{font-size:12px;color:var(--content);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.brow .l.dim{color:var(--dim);font-style:italic}
.brow .r{font-size:12px;font-variant-numeric:tabular-nums;color:var(--content);text-align:right}
.brow .hd{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);min-height:20px;border-bottom:1px solid var(--border-subtle)}
.hatch{background-image:repeating-linear-gradient(135deg,rgba(255,255,255,.1) 0 3px,transparent 3px 6px)!important}
.tbrow{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1.2fr) 76px;align-items:center;min-height:22px}
.tbrow .trk{height:6px;border-radius:3px;background:var(--raised);position:relative}
.tbrow .trk i{position:absolute;left:0;top:0;bottom:0;border-radius:3px}

.mini{display:grid;gap:8px;grid-template-columns:repeat(4,1fr)}
.mini div{background:var(--base2);border:1px solid var(--border-subtle);border-radius:8px;padding:8px 10px;min-height:56px}
.mini div b{display:block;color:var(--muted);font-weight:500;font-size:10.5px;margin-bottom:3px}
.mini div span{font-size:14px;font-weight:600}

/* Reference numbers for discussion: every .mc card, in page order */
main{counter-reset:card}
.mc::after{counter-increment:card;content:counter(card);position:absolute;top:8px;right:8px;min-width:20px;height:20px;padding:0 5px;border-radius:10px;background:var(--info);color:#fff;font:600 11px/20px var(--sans);text-align:center;font-variant-numeric:tabular-nums;pointer-events:none}
.mc .t{padding-right:22px}

.srcnote{margin-top:48px;padding-top:20px;border-top:1px solid var(--border-subtle);color:var(--dim);font-size:12px;max-width:900px}
.srcnote b{color:var(--muted)}
"""

def card(title, value, suffix="", delta=None, delta_tone="", compare=None, viz="", foot_badge=None, foot_badge_tone="", foot_meta=None, link=True, size="S"):
    chev = '<span class="chev">›</span>' if link else ""
    cls = "mc link" if link else "mc"
    dl = ""
    if delta or compare:
        dl = f'<div class="dl">{f"<span class=\"b {delta_tone}\">{delta}</span>" if delta else ""}{f"<span class=\"m\">{compare}</span>" if compare else ""}</div>'
    foot = ""
    if foot_badge or foot_meta:
        foot = f'<div class="foot">{f"<span class=\"b {foot_badge_tone}\">{foot_badge}</span>" if foot_badge else "<span></span>"}{f"<span class=\"m\">{foot_meta}</span>" if foot_meta else ""}</div>'
    sfx = f'<small>{suffix}</small>' if suffix else ""
    return (f'<div class="{size}"><div class="{cls}"><div class="t"><span class="tx">{title}</span></div>'
            f'<div class="v">{value}{sfx}{chev}</div>{dl}{viz}{foot}</div></div>')


def main():
    L1 = [14,18,16,21,19,24,22,26,23,27,29,31,33,36,34,38,41,39,43,46,44,48,51,49,53,56,58,61,64,67,70]
    s_throughput = spark_svg(L1, aria="Merged PRs/day, 31 days, Sep 26 to Oct 26")
    spark_dates = spark_date_labels("Sep 26", "Oct 26")

    leader_cards = []
    leader_cards.append(card(
        "Throughput — merged PRs / day", "70", link=True,
        delta="▲ 6 · +9.4%", delta_tone="good", compare="vs prev 7d · 64",
        viz=f'<div class="viz">{s_throughput}{spark_dates}</div>',
        foot_badge="target 50 / day", foot_badge_tone="good",
        foot_meta="n = 70 · as of 13:10 UTC", size="S"))

    leader_cards.append(card(
        "PR → merge, median", "1.6h", link=True,
        delta="▼ 0.7h · −30.4%", delta_tone="good", compare="vs prev era · 2.3h",
        foot_badge="target &lt; 4h", foot_badge_tone="good",
        foot_meta="n = 20 · as of 13:10 UTC", size="S"))

    leader_cards.append(card(
        "Review coverage", "95%", link=True,
        delta="▲ 8.5 pp", delta_tone="good", compare="19 of 20 merged PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:95%"></i></div></div>',
        foot_badge="target &gt; 90%", foot_badge_tone="good",
        foot_meta="n = 20 · as of 13:10 UTC", size="S"))

    leader_cards.append(card(
        "Real-work share of merged PRs", "82.7%", link=True,
        compare="91 of 110 merged PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i style="width:82.7%"></i></div></div>',
        foot_badge="10.9% Dependabot · 6.4% self-config", foot_badge_tone="",
        foot_meta="n = 110 · whole period", size="S"))

    leader_cards.append(card(
        "Merge retry rate", "12%", link=True,
        delta="▼ 38 pp", delta_tone="good", compare="vs 50% (glm, mistagged, n=2)",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:12%"></i></div></div>',
        foot_badge="target &lt; 20%", foot_badge_tone="good",
        foot_meta="n = 18 PRs · 13:10 UTC", size="S"))

    leader_cards.append(card(
        "Cost per merged PR", "39.1M<small style='font-size:13px'> tok</small>", link=True,
        delta="▼ 9.1M · −18.9%", delta_tone="good", compare="vs prev era · 48.2M",
        foot_badge="target &lt; 50M tok", foot_badge_tone="good",
        foot_meta="median · n = 20", size="S"))

    # Cost per PR in USD — this project tracks tokens, not $ (self-hosted
    # qwen/glm, no litellm price entry), so there is no real USD figure to
    # show here. Placed anyway, at the user's request, as an illustrative
    # stand-in: it applies a stated placeholder rate to the real median
    # token figure above so a developer can see the card shape; the "illus."
    # badge and foot note are load-bearing, not decorative — remove them and
    # this becomes a fabricated number.
    illus_rate_per_m = 0.50
    illus_usd = 39.1 * illus_rate_per_m
    leader_cards.append(card(
        "Cost per merged PR (USD)", f"${illus_usd:.2f}", link=False,
        compare="39.1M tok × $0.50/M tok (placeholder rate)",
        foot_badge="illus. — no real $/tok for self-hosted qwen/glm", foot_badge_tone="n",
        foot_meta="n = 20 · hypothetical", size="S"))

    leader_cards.append(card(
        "Rework rate — needed a fix round", "15%", link=True,
        compare="3 of 20 merged, issue-linked PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="warn" style="width:15%"></i></div></div>',
        foot_badge="target &lt; 10%", foot_badge_tone="warn",
        foot_meta="n = 20 · as of 13:10 UTC", size="S"))

    # Spend by pipeline breakdown (MC-06, size T)
    breakdown_rows = [
        ("qwen · implementation", "13.8M", "", False),
        ("qwen · testing", "6.1M", "", False),
        ("qwen · expansion", "4.9M", "", False),
        ("qwen · orchestrator", "4.5M", "", False),
        ("glm (mistagged, n=2)", "2.0M", "watch", True),
    ]
    bcols = "grid-template-columns:minmax(0,1fr) 56px 54px"
    rows_html = f'<div class="brow" style="{bcols};font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);min-height:20px"><span>Source</span><span style="text-align:right">tok (med.)</span><span></span></div>'
    for label, val, flag, hatch in breakdown_rows:
        cls = "brow hatch" if hatch else "brow"
        flagtag = f'<span class="b n">{flag}</span>' if flag else ''
        rows_html += f'<div class="{cls}" style="{bcols}"><span class="l">{label}</span><span class="r">{val}</span><span>{flagtag}</span></div>'
    spend_card = (f'<div class="T"><div class="mc link" style="height:100%"><div class="t"><span class="tx">Spend by pipeline / worker type</span></div>'
                  f'<div class="v">33.3M<small>total tok, median per issue</small><span class="chev">›</span></div>'
                  f'<div class="viz" style="margin-top:10px;display:grid;flex:1">{rows_html}</div></div></div>')

    leader_grid = "".join(leader_cards) + spend_card

    # ---- Operator set ----
    op_cards = []
    op_cards.append(card(
        "Conversations by worker type", "251", link=True,
        compare="window total, slot_policy era",
        viz='<div class="viz" style="margin-top:8px;display:grid">' +
            ''.join(f'<div class="brow" style="grid-template-columns:minmax(0,1fr) 56px"><span class="l">{n}</span><span class="r">{v}</span></div>'
                    for n, v in [("worker:expansion","61"),("worker:implementation","47"),("worker:testing","40"),("reviewer","23"),("worker:merge","21"),("orchestrator","41")]) +
            '</div>',
        size="T"))

    tb_rows = [
        ("Expansion", 11.5, 36.3, "11.5m / —"),
        ("Implementation", 36.3, 36.3, "36.3m / —"),
        ("Testing", 24.7, 36.3, "24.7m / —"),
        ("Merge", 10.0, 36.3, "10.0m / —"),
    ]
    max_v = max(v for _, v, _, _ in tb_rows)
    tb_html = '<div class="tbrow" style="color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;min-height:20px"><span>Stage</span><span>median duration</span><span style="text-align:right">value</span></div>'
    for name, v, _, txt in tb_rows:
        pct = v / max_v * 100
        tb_html += f'<div class="tbrow"><span class="l">{name}</span><div class="trk"><i style="width:{pct:.0f}%;background:color-mix(in srgb,var(--primary) 75%,transparent)"></i></div><span class="r">{txt}</span></div>'
    op_cards.append(f'<div class="T"><div class="mc link" style="height:100%"><div class="t"><span class="tx">Worker duration by stage · median</span></div><div class="v">36.3m<small>longest stage: implementation</small><span class="chev">›</span></div><div class="viz" style="margin-top:10px;display:grid">{tb_html}</div></div></div>')

    op_cards.append(card(
        "Host occupancy, time-weighted mean", "7.52", link=True,
        delta="▲ 0.72 · +11%", delta_tone="good", compare="vs prev era · 6.80",
        foot_badge="peak 17, flat", foot_badge_tone="",
        foot_meta="as of 13:10 UTC", size="S"))

    # System load (host CPU/I-O, breakdown card) — real sysstat numbers,
    # stability -> slot_policy era split (sysstat_metrics/era2_to_era3_report.md).
    load_rows = [
        ("%user", "1.16%", "1.13x vs prev era"),
        ("%system", "0.66%", "1.53x vs prev era"),
        ("%iowait", "0.05%", "2.32x vs prev era"),
        ("%idle", "95.89%", "—"),
    ]
    lcols = "grid-template-columns:minmax(0,1fr) 56px 1fr"
    load_html = f'<div class="brow" style="{lcols};font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);min-height:20px"><span>Metric</span><span style="text-align:right">time-wtd mean</span><span></span></div>'
    for name, val, note in load_rows:
        load_html += f'<div class="brow" style="{lcols}"><span class="l">{name}</span><span class="r">{val}</span><span class="m">{note}</span></div>'
    op_cards.append(f'<div class="T"><div class="mc" style="height:100%"><div class="t"><span class="tx">Host CPU / I-O load, time-weighted mean</span></div><div class="v">4.11%<small>non-idle (user+sys+iowait+steal)</small></div><div class="viz" style="margin-top:10px;display:grid">{load_html}</div><div class="foot"><span class="m">peak single-sample non-idle 22.8%, not saturated</span></div></div></div>')

    op_cards.append(card(
        "LLM cache hit rate", "95.8%", link=False,
        delta="▲ 0.6 pp", delta_tone="good", compare="vs launch · 95.2%",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:95.8%"></i></div></div>',
        foot_badge="target &gt; 90%", foot_badge_tone="good",
        foot_meta="aggregate, occupancy regime", size="S"))

    op_cards.append(card(
        "Tool-call error rate", "7.3%", link=False,
        delta="▼ 1.5 pp", delta_tone="good", compare="vs launch · 8.8%",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="good" style="width:7.3%"></i></div></div>',
        foot_badge="target &lt; 10%", foot_badge_tone="good",
        foot_meta="140,311 calls scoped · whole period", size="S"))

    op_cards.append(card(
        "Orchestrator tick cadence, median", "16.0m", link=False,
        compare="41 ticks · slot_policy era",
        foot_badge="", foot_meta="min 8.2m · max 30.2m", size="S"))

    op_cards.append(card(
        "KV-cache budget in use (replica)", "612K<small style='font-size:13px'> / 786K tok</small>", link=True,
        viz='<div class="viz" style="margin-top:12px"><div class="track lg"><i class="warn" style="width:78%"></i><u style="left:80%"></u><u style="left:100%;background:var(--danger)"></u></div></div>',
        foot_badge="78% · warn at 80%", foot_badge_tone="warn",
        foot_meta="live KV tokens, this engine", size="S"))

    op_cards.append(card(
        "Testing-worker crash/stall retry rate", "20%", link=True,
        compare="4 of 20 merged, issue-linked PRs",
        viz='<div class="viz" style="margin-top:12px"><div class="track"><i class="warn" style="width:20%"></i></div></div>',
        foot_badge="target &lt; 10%", foot_badge_tone="warn",
        foot_meta="n = 20 · as of 13:10 UTC", size="S"))

    # Variant comparison (MC-07, later) - size L
    vcols = "grid-template-columns:minmax(0,1fr) 40px 56px 84px 68px"
    variant_html = (
        f'<div class="brow" style="{vcols};font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);min-height:20px"><span>Variant</span>'
        f'<span style="text-align:right">n</span><span style="text-align:right">Value</span>'
        f'<span>vs control</span><span>Guardrails</span></div>'
        f'<div class="brow" style="{vcols}"><span class="l">agent-v12 <span class="b" style="margin-left:4px">control</span></span><span class="r">412</span><span class="r">91.2%</span><span class="m">—</span><span class="m">—</span></div>'
        f'<div class="brow" style="{vcols}"><span class="l">agent-v13 <span class="b info" style="margin-left:4px">candidate</span></span><span class="r">388</span><span class="r">93.1%</span><span><span class="b good">▲ 1.9 pp</span></span><span class="m" style="letter-spacing:2px"><span style="color:var(--success)">✓</span> <span style="color:var(--success)">✓</span> <span style="color:var(--danger)">✕</span></span></div>'
        f'<div class="brow hatch" style="{vcols}"><span class="l">agent-v13-skills <span class="b info" style="margin-left:4px">candidate</span></span><span class="r" style="color:var(--warning-fg)">12</span><span class="r" style="color:var(--dim)">—</span><span><span class="b n">too few runs</span></span><span class="m">—</span></div>'
    )
    op_cards.append(f'<div class="L"><div class="mc" style="height:100%"><div class="t"><span class="tx">Run success rate by variant · 7d</span></div><div class="v">91.2%<small>control · agent-v12</small></div><div class="viz" style="margin-top:10px;display:grid">{variant_html}</div></div></div>')

    # Series chart (MC-09, later) - size L
    series_vals = [9,11,8,13,11,16,14,21,19,27,33,53]
    s_bars = bars_svg(series_vals, labels=["Oct 21", "Nov 2"])
    op_cards.append(f'<div class="L"><div class="mc" style="height:100%"><div class="t"><span class="tx">Merged PRs per day · whole experiment</span></div><div class="v">53<small>last day · 12 days shown</small></div><div class="viz" style="margin-top:8px">{s_bars}</div><div class="foot"><span class="m"><span style="display:inline-block;width:14px;border-top:1px dashed var(--dim);vertical-align:middle;margin-right:4px"></span>regime boundaries omitted for clarity</span><span class="m">n = 267 · whole period</span></div></div></div>')

    op_grid = "".join(op_cards)

    html = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>sample-dark-factory · Overview (illustrative mockup)</title>
<style>{CSS}.draft-badge{{position:fixed;top:12px;right:16px;z-index:1000;padding:6px 12px;border-radius:6px;font:700 13px/1 ui-sans-serif,system-ui,sans-serif;letter-spacing:.08em;color:#fff;box-shadow:0 1px 3px rgba(0,0,0,.3)}}.draft-badge a{{color:inherit;text-decoration:none}}.draft-badge.d1{{background:#6b7280}}.draft-badge.d2{{background:#2563eb}}.draft-badge.below-topbar{{top:72px}}</style>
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
      <div class="kicker">Factory dashboard · illustrative mockup</div>
      <h1>Overview</h1>
    </div>
  </div>

  <div class="goal">
    <div><div class="lbl">Goal</div><div class="txt">Take incoming user issues from triage to a reviewed, merged pull request without a person repairing the pipeline.</div></div>
    <div class="kpis">
      {card("Issues → merged PR", "70", link=True, compare="vs prev 31d · 64", viz=f'<div class="viz">{s_throughput}{spark_dates}</div>', foot_badge="target 50 / day", foot_badge_tone="good", size="S").replace('class="mc link"','class="mc link s"')}
      {card("Median time to PR", "1.6h", link=False, foot_badge="target &lt; 4h", foot_badge_tone="good", size="S").replace('class="mc"','class="mc s"')}
      {card("Cost per merged PR", "39.1M tok", link=False, foot_badge="target &lt; 50M tok", foot_badge_tone="good", size="S").replace('class="mc"','class="mc s"')}
    </div>
  </div>

  <div class="flow">
    {card("Conversations this era", "251", link=False, foot_meta="slot_policy era · 11.1h window", size="S")}
    {card("Open, not yet reviewed", "1", link=True, foot_meta="PR #704 · no bot review found", size="S")}
    {card("Auto-resolved by rules", "17", link=False, foot_meta="last 7 days · up from 9", size="S")}
    {card("Escalated to people", "0", link=False, foot_meta="none this era", size="S")}
  </div>

  <div class="sectionhead">
    <h2>Metrics <span class="cap">9 of 9 leader cards shown</span></h2>
    <div class="tabs"><span class="on">Leaders</span><span>Operators</span><select><option>30d</option></select></div>
  </div>
  <div class="grid">{leader_grid}</div>

  <div class="sectionhead">
    <h2>Operator metrics <span class="cap">no cap · scrolling section</span></h2>
    <div class="tabs"><span>Leaders</span><span class="on">Operators</span><select><option>7d</option></select></div>
  </div>
  <div class="grid">{op_grid}</div>

  <div class="srcnote">
    <b>What this is.</b> An illustrative mockup, not a shipped feature. Card sizes, the S/T/L grid,
    tokens and the <code>.mc</code> card component are taken as-is from
    <a href="https://github.com/OpenHands/OpenHands/pull/20068">OpenHands/OpenHands PR #20068</a>
    (<code>.pr/factory-metrics/index.html</code> sheets 02-05, <code>card-sizes.html</code>).
    MC-07 (variant comparison) and MC-09 (series chart) are the sheet's own "later" card types,
    used here deliberately to show two real operator needs for them.
    <b>The numbers are real</b>, taken from <code>OpenHands-Collab/intel-experiments</code>'s
    checkpoint snapshot <code>docs/checkpoints/reports/2026-10-26 13:10/</code> (slot_policy era)
    and its whole-period weekly summary <code>docs/weekly-reports/2026-10-26-maven-2-experiment-summary.md</code>,
    not live data — see <code>src/experiment-dashboard/METRICS.md</code> for the full list and provenance.
  </div>
</main>
</body>
</html>"""

    out = pathlib.Path(__file__).resolve().parent.parent.parent / "experiment-dashboard.html"
    out.write_text(html)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
