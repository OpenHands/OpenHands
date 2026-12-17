# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Shared page chrome and drawing helpers for the DRAFT 3 card sheets.

The card component (.mc), its tokens and the S/T/L grid come unchanged from the
DRAFT 1 experiment dashboard, so the sheets look like experiment-dashboard-revised.html.
"""
import html
import itertools
import pathlib
import sys

D1 = pathlib.Path(__file__).resolve().parents[2] / "factory-metrics" / "src" / "experiment-dashboard"
sys.path.insert(0, str(D1))
from build import CSS as CARD_CSS  # noqa: E402
from gen_spark import spark_svg  # noqa: E402

DOC_CSS = """
:root{--doc:#e8eaf0;--paper:#fff;--ink:#12151c;--ink2:#4a5263;--ink3:#7a8294;--rule:#c9ced9;--rule2:#e3e6ed;
  --rl:#e0245e;--ann:#2563eb}
body{background:var(--doc);color:var(--ink)}
.doc{max-width:1360px;margin:0 auto;padding:24px 24px 80px}
.doc code{background:#eef0f5;border:1px solid var(--rule2);border-radius:4px;padding:0 4px;color:#27304a;font-size:.86em}
.doc a{color:var(--ann)}
.ab code{background:var(--raised);border:0;color:var(--muted)}
.cover{background:var(--paper);border:1px solid var(--rule);border-radius:10px;padding:24px 28px}
.cover h1{margin:0 0 6px;font-size:28px;letter-spacing:-.02em}
.cover p{margin:6px 0;color:var(--ink2);max-width:90ch}
.toc{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}
.toc a{font-size:12.5px;text-decoration:none;border:1px solid var(--rule);border-radius:6px;padding:3px 9px;color:var(--ink2);background:#f7f8fb}
.sheet{background:var(--paper);border:1px solid var(--rule);border-radius:10px;margin-top:24px;overflow:hidden}
.sheet>header{display:flex;align-items:baseline;gap:14px;padding:14px 24px;border-bottom:1px solid var(--rule);background:#f7f8fb}
.sheet>header .no{font-family:var(--mono);font-size:12px;color:var(--ink3);border:1px solid var(--rule);border-radius:4px;padding:1px 7px;background:#fff}
.sheet>header h2{margin:0;font-size:18px}
.sheet>header .sub{margin-left:auto;font-size:12px;color:var(--ink3);text-align:right;max-width:60ch}
.sheet>.body{padding:20px 24px}
.sheet p{color:var(--ink2);font-size:13px;max-width:100ch;margin:6px 0 12px}
.ab{position:relative;background:var(--base);border-radius:10px;padding:28px 24px 24px;color:var(--content)}
.ab .cap{position:absolute;left:12px;top:7px;font:10.5px var(--mono);color:var(--dim);letter-spacing:.04em}
.ab .grid{margin-bottom:0}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;align-items:start}
.spec{display:grid;grid-template-columns:330px minmax(0,1fr);gap:24px;padding:18px 0;border-top:1px solid var(--rule2)}
.spec:first-child{border-top:0;padding-top:0}
.spec.wide{grid-template-columns:620px minmax(0,1fr)}
.spec h3{margin:0 0 2px;font-size:15px}
.spec .lead{margin:4px 0 10px;color:var(--ink2);font-size:13px}
.chip{display:inline-block;font-size:11px;font-weight:600;border-radius:999px;padding:1px 9px;border:1px solid var(--rule);background:#f4f5f8;color:var(--ink2);white-space:nowrap}
.chip.dec{background:#e6f5ec;border-color:#b4dcc3;color:#0f6b31}
.chip.pro{background:#eaeefe;border-color:#c3cdf6;color:#2c3f9c}
.chip.opn{background:#fff4de;border-color:#efd199;color:#8a5200}
.chip.lvl{font-family:var(--mono);font-weight:500}
.chip.later{border-style:dashed;color:var(--ink3)}
.stephead{display:flex;align-items:center;gap:8px;margin:0 0 2px}
table.t{width:100%;border-collapse:collapse;font-size:12.5px;margin:6px 0}
table.t th{background:#f2f4f8;text-align:left;font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink3);padding:7px 10px;border-bottom:1px solid var(--rule)}
table.t td{padding:7px 10px;border-bottom:1px solid var(--rule2);vertical-align:top}
table.t tr:last-child td{border-bottom:0}
pre.json{margin:10px 0 0;background:#10141c;color:#d5dcea;border-radius:8px;padding:12px 14px;font:11.5px/1.55 var(--mono);overflow:auto;white-space:pre-wrap}
.pinref{display:inline-grid;place-items:center;width:17px;height:17px;border-radius:50%;background:var(--rl);color:#fff;font:600 10px/1 var(--sans);flex:none;vertical-align:middle;margin:0 2px}
.mc .pinref{position:relative;z-index:2}
.mc::after{content:attr(data-n)}
.mc:not([data-n])::after{display:none}
.W{grid-column:1 / -1;grid-row:span 3}
.tip{display:inline-block;background:var(--cg800);border:1px solid var(--border);border-radius:6px;padding:6px 9px;font-size:11.5px;line-height:16px;color:var(--content);margin:6px 8px 0 0}
.tip b{display:block;font-weight:600}
.tip .m{color:var(--muted)}
.draft-badge{position:fixed;top:12px;right:16px;z-index:1000;padding:6px 12px;border-radius:6px;font:700 13px/1 var(--sans);letter-spacing:.08em;color:#fff;background:#7c3aed;box-shadow:0 1px 3px rgba(0,0,0,.3)}
.draft-badge a{color:inherit;text-decoration:none}
.src{margin-top:24px;color:var(--ink3);font-size:12px;max-width:110ch}
"""

STATUS = {"decided": ("dec", "Decided"), "proposed": ("pro", "Proposed"), "open": ("opn", "Open")}
_ids = itertools.count(1)


def esc(s):
    return html.escape(str(s), quote=False)


def pin(n):
    return f'<span class="pinref">{n}</span>'


def chip(text, kind=""):
    return f'<span class="chip {kind}">{text}</span>'


def status(key):
    kind, label = STATUS[key]
    return chip(label, kind)


def level(name, later=False):
    return chip(name, "lvl later" if later else "lvl")


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="t"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def sheet(no, sid, title, sub, body):
    return (f'<section class="sheet" id="{sid}"><header><span class="no">{no}</span><h2>{title}</h2>'
            f'<span class="sub">{sub}</span></header><div class="body">{body}</div></section>')


def board(inner, cap="", grid=True, style=""):
    content = f'<div class="grid" style="grid-auto-flow:row dense;{style}">{inner}</div>' if grid else inner
    return f'<div class="ab"><span class="cap">{cap}</span>{content}</div>'


def spec(art, title, lead, detail, wide=False):
    return (f'<div class="spec{" wide" if wide else ""}"><div>{art}</div><div><h3>{title}</h3>'
            f'<p class="lead">{lead}</p>{detail}</div></div>')


def json_block(text):
    return f'<pre class="json">{esc(text)}</pre>'


def num(card_html, n):
    return card_html.replace('<div class="mc', f'<div data-n="{n}" class="mc', 1)


def bars(values, states=None, reported=None, width=510, height=128, labels=None):
    """Bars with bucket states: complete (solid), partial (hatch and outline),
    missing (dotted outline at the baseline). A dim dot under a bar means some
    of its periods were not reported. The chart grows to fill the card; `height`
    is its minimum."""
    n = len(values)
    states = states or ["complete"] * n
    reported = reported or [None] * n
    hi = max(v for v in values if v is not None) or 1
    gap = 4
    bw = (width - gap * (n - 1)) / n
    vh = 100
    base = vh - 8
    usable = base - 4
    pid = f"h{next(_ids)}"
    parts = [f'<defs><pattern id="{pid}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
             f'<rect width="6" height="6" fill="rgba(255,255,255,.12)"/><rect width="3" height="6" fill="rgba(255,255,255,.5)"/>'
             f'</pattern></defs>',
             f'<line x1="0" x2="{width}" y1="{base}" y2="{base}" stroke="#404040" stroke-width="1" vector-effect="non-scaling-stroke"/>']
    for i, (v, st, rep) in enumerate(zip(values, states, reported)):
        x = i * (bw + gap)
        if st == "missing":
            parts.append(f'<rect x="{x + .5:.2f}" y="{base - 8}" width="{bw - 1:.2f}" height="8" rx="1" fill="none" '
                         f'stroke="#979797" stroke-width="1" stroke-dasharray="2 2" vector-effect="non-scaling-stroke"/>')
        else:
            h = usable * v / hi
            fill = f"url(#{pid})" if st == "partial" else "rgba(255,255,255,.7)"
            stroke = ' stroke="rgba(255,255,255,.6)" stroke-width="1" vector-effect="non-scaling-stroke"' if st == "partial" else ""
            parts.append(f'<rect x="{x:.2f}" y="{base - h:.2f}" width="{bw:.2f}" height="{h:.2f}" rx="1" fill="{fill}"{stroke}/>')
        if st == "complete" and rep and rep[0] < rep[1]:
            parts.append(f'<rect x="{x + bw / 2 - 2:.2f}" y="{base + 3}" width="4" height="3" rx="1" fill="#737373"/>')
    svg = (f'<svg style="display:block;width:100%;flex:1 1 auto;min-height:{height - 16}px" viewBox="0 0 {width} {vh}" '
           f'preserveAspectRatio="none" role="img">{"".join(parts)}</svg>')
    lab = ""
    if labels:
        lab = (f'<div style="display:flex;justify-content:space-between;margin-top:2px">'
               f'<span class="m" style="color:var(--dim)">{labels[0]}</span><span class="m" style="color:var(--dim)">{labels[1]}</span></div>')
    return f'<div style="display:flex;flex-direction:column;flex:1 1 auto;min-height:0">{svg}{lab}</div>'


def spark(values, partial_last=False, width=330, height=32, aria="Trend"):
    """Sparkline. With partial_last, the last segment is dashed and the end dot hollow."""
    if not partial_last:
        return spark_svg(values, width=width, height=height, aria=aria)
    n, lo, hi, pad = len(values), min(values), max(values), 3
    rng = (hi - lo) or 1
    pts = [(pad + i * (width - 2 * pad) / (n - 1), pad + (1 - (v - lo) / rng) * (height - 2 * pad)) for i, v in enumerate(values)]
    solid = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts[:-1])
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    return (f'<svg class="spark" viewBox="0 0 {width} {height}" preserveAspectRatio="none" role="img" aria-label="{aria}">'
            f'<polyline points="{solid}" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>'
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="currentColor" stroke-width="1.5" stroke-dasharray="3 3"/>'
            f'<circle cx="{x2:.2f}" cy="{y2:.2f}" r="3" fill="var(--base)" stroke="currentColor" stroke-width="1.5"/></svg>')


def page(title, kicker, cover_html, sheets_html, toc):
    toc_html = "".join(f'<a href="#{sid}">{label}</a>' for sid, label in toc)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><style>{CARD_CSS}{DOC_CSS}</style></head>
<body>
<div class="draft-badge"><a href="../factory-metrics/DRAFTS.md" title="How the drafts differ">DRAFT 3</a></div>
<div class="doc">
<section class="cover">{chip(kicker, "pro")} {chip("Card sheet")}
<h1>{esc(title)}</h1>{cover_html}<div class="toc">{toc_html}</div></section>
{sheets_html}
</div></body></html>"""
