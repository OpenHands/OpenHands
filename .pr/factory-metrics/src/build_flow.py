#!/usr/bin/env python3
"""Build ../flow.html from ../FLOW.md, so the two cannot drift apart.

FLOW.md stays the source. This page reads its table and its closing notes,
and lays each step out as a card with a picture of the whole path on top.

Usage:  python3 .pr/factory-metrics/src/build_flow.py
"""
import html
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "FLOW.md"
OUT = HERE.parent / "flow.html"

AUTOMATION = "https://github.com/OpenHands/automation/blob/main/openhands/automation/"
CANVAS = "https://github.com/OpenHands/OpenHands/blob/jpshackelford/factory-overview-cards/src/"
LINEAR = "https://linear.app/all-hands-ai/issue/"
DOCS = "https://github.com/OpenHands/OpenHands/blob/docs/factory-metrics-design-discussion/.pr/factory-metrics/"

STATUS = {
    "✅": ("ok", "Merged"),
    "🔶": ("pr", "Open PR"),
    "🔧": ("fix", "Fix PR"),
    "📝": ("tkt", "Ticket only"),
    "⬜": ("none", "No ticket"),
    "❌": ("gap", "Known gap"),
    "🧪": ("proto", "Prototype"),
}

# Where each step's code lives, for the picture at the top.
LANE = {1: "plugin", 2: "plugin", 3: "service", 4: "service", 5: "service",
        6: "service", 7: "both", 8: "both", 9: "canvas"}
LANE_LABEL = {"plugin": "Plugin repo", "service": "Automation service",
              "both": "Service, prototyped in Canvas", "canvas": "Canvas"}


def inline(text: str) -> str:
    """The small part of Markdown that FLOW.md uses in its cells."""
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", lambda m: f"<code>{m.group(1)}</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"_([^_]+)_", r"<em>\1</em>", out)
    out = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', out)
    out = re.sub(r"\b(OHE-\d+)\b", lambda m: f'<a href="{LINEAR}{m.group(1)}">{m.group(1)}</a>', out)
    return out


def link_files(cell_html: str, base: str) -> str:
    """Make each file or folder path in a Code list a GitHub link."""
    def repl(m):
        path = m.group(1)
        if "/" not in path and not re.search(r"\.(py|ts|tsx)$", path):
            return m.group(0)
        return f'<a class="file" href="{base}{path}"><code>{path}</code></a>'
    return re.sub(r"<code>([\w./-]+\.(?:py|ts|tsx)|[\w./-]+/)</code>", repl, cell_html)


def split_status(cell: str):
    lines = cell.split("<br>")
    name = re.sub(r"\*\*|\d+\.\s*", "", lines[0]).strip()
    chips = []
    for line in lines[1:]:
        emoji = next((e for e in STATUS if line.startswith(e)), None)
        if emoji is None:
            continue
        cls, label = STATUS[emoji]
        note = line[len(emoji):].strip()
        chips.append((cls, label, note))
    return name, chips


def parse(md: str):
    rows = [l for l in md.splitlines() if re.match(r"^\| \*\*\d\. ", l)]
    steps = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split(" | ")]
        step_cell, what, use_code, sample = cells
        number = int(re.search(r"\*\*(\d)\.", step_cell).group(1))
        name, chips = split_status(step_cell)
        use, code = use_code.split("<br><br>**Code:**<br>")
        use = use.removeprefix("**Use:**<br>")
        caption, pre = "", sample
        if not sample.startswith("<pre>"):
            caption, pre = sample.split("<br><pre>", 1)
            pre = "<pre>" + pre
        pre = pre.removeprefix("<pre>").removesuffix("</pre>").replace("<br>", "\n")
        steps.append(dict(n=number, name=name, chips=chips, what=what.split("<br>"),
                          use=use, code=code, caption=caption, sample=pre))
    gaps = re.search(r"## What the gaps mean\n\n(.*)", md, re.S).group(1).strip()
    return steps, [g.removeprefix("- ") for g in gaps.splitlines() if g.startswith("- ")]


def render_lines(cell: str) -> str:
    parts = [p for p in cell.split("<br>")]
    blocks, current = [], []
    for p in parts:
        if p == "":
            blocks.append(current)
            current = []
        else:
            current.append(p)
    blocks.append(current)
    return "".join("<p>" + "<br>".join(inline(x) for x in b) + "</p>" for b in blocks if b)


def code_html(cell: str) -> str:
    lines = cell.split("<br>")
    base = AUTOMATION if lines[0] == "automation" else CANVAS
    body = render_lines("<br>".join(lines))
    return link_files(body, base)


def highlight(sample: str) -> str:
    out = html.escape(sample, quote=False)
    out = re.sub(r"^(GET|POST|PUT|PATCH|DELETE)\b", r'<span class="verb">\1</span>', out, flags=re.M)
    out = re.sub(r'(&quot;|")([\w.$-]+)("\s*:)', r'<span class="k">"\2"</span>:', out)
    out = re.sub(r'(:\s*)("[^"\n]*")', r'\1<span class="s">\2</span>', out)
    out = re.sub(r"(\$[A-Z_]+)", r'<span class="env">\1</span>', out)
    return out


def step_card(s) -> str:
    chips = "".join(
        f'<span class="chip {cls}" title="{label}">{label}'
        + (f'<span class="note">{inline(note)}</span>' if note else "") + "</span>"
        for cls, label, note in s["chips"])
    what = "".join(f"<li>{inline(w)}</li>" for w in s["what"])
    caption = f'<div class="cap">{inline(s["caption"])}</div>' if s["caption"] else ""
    lane = LANE[s["n"]]
    return f"""
<section class="step lane-{lane}" id="step-{s['n']}">
  <header>
    <span class="num">{s['n']}</span>
    <div class="title"><h2>{html.escape(s['name'])}</h2><span class="where">{LANE_LABEL[lane]}</span></div>
    <div class="chips">{chips}</div>
  </header>
  <div class="body">
    <div class="text">
      <h3>What happens</h3><ul>{what}</ul>
      <div class="two">
        <div><h3>Interfaces</h3>{render_lines(s['use'])}</div>
        <div><h3>Code</h3>{code_html(s['code'])}</div>
      </div>
    </div>
    <div class="sample"><h3>Sample input</h3>{caption}<pre>{highlight(s['sample'])}</pre></div>
  </div>
</section>"""


def overview(steps) -> str:
    nodes = []
    for s in steps:
        worst = s["chips"][-1][0] if s["chips"] else "ok"
        dots = "".join(f'<i class="dot {c}" title="{l}"></i>' for c, l, _ in s["chips"])
        nodes.append(f'<a class="node lane-{LANE[s["n"]]}" href="#step-{s["n"]}" data-state="{worst}">'
                     f'<span class="n">{s["n"]}</span><span class="nm">{html.escape(s["name"])}</span>'
                     f'<span class="dots">{dots}</span></a>')
    legend = "".join(f'<span><i class="dot {c}"></i>{l}</span>' for c, l in STATUS.values())
    lanes = "".join(f'<span class="lk lane-{k}">{v}</span>' for k, v in LANE_LABEL.items())
    return (f'<nav class="path">{"<b class=arrow>→</b>".join(nodes)}</nav>'
            f'<div class="legend"><div>{lanes}</div><div>{legend}</div></div>')


CSS = """
:root{--doc:#e8eaf0;--paper:#fff;--ink:#12151c;--ink2:#4a5263;--ink3:#7a8294;--rule:#c9ced9;--rule2:#e3e6ed;--ann:#2563eb;
  --plugin:#7c3aed;--service:#0f766e;--both:#b45309;--canvas:#2563eb;
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--doc);color:var(--ink);font:14px/1.55 var(--sans)}
.doc{max-width:1240px;margin:0 auto;padding:24px 24px 80px}
a{color:var(--ann)}
code{font:12.5px var(--mono);background:#eef0f5;border:1px solid var(--rule2);border-radius:4px;padding:0 4px;color:#27304a}
.cover{background:var(--paper);border:1px solid var(--rule);border-radius:12px;padding:24px 28px}
.cover h1{margin:0 0 6px;font-size:28px;letter-spacing:-.02em}
.cover p{margin:6px 0;color:var(--ink2);max-width:92ch}
.cover .by{font-style:italic;color:var(--ink3);font-size:13px}
.links{display:flex;gap:8px;margin-top:14px;flex-wrap:wrap}
.links a{font-size:12.5px;text-decoration:none;border:1px solid var(--rule);border-radius:6px;padding:3px 10px;color:var(--ink2);background:#f7f8fb}
.path{display:flex;align-items:stretch;gap:4px;margin-top:20px;overflow-x:auto;padding-bottom:4px}
.arrow{align-self:center;color:var(--ink3);font-weight:400}
.node{flex:1 1 0;min-width:108px;display:flex;flex-direction:column;gap:4px;text-decoration:none;color:var(--ink);
  background:#fff;border:1px solid var(--rule);border-top:4px solid var(--lane);border-radius:8px;padding:8px 10px}
.node:hover{box-shadow:0 2px 8px rgba(0,0,0,.08)}
.node .n{font:600 11px var(--mono);color:var(--lane)}
.node .nm{font-weight:600;font-size:13px;line-height:1.25}
.node .dots{display:flex;gap:4px;margin-top:auto}
.lane-plugin{--lane:var(--plugin)}.lane-service{--lane:var(--service)}.lane-both{--lane:var(--both)}.lane-canvas{--lane:var(--canvas)}
.legend{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px 24px;margin-top:10px;font-size:12px;color:var(--ink2)}
.legend>div{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
.legend span{display:inline-flex;align-items:center;gap:5px}
.lk{border-left:4px solid var(--lane);padding-left:6px}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;background:var(--c);flex:none}
.dot.ok,.chip.ok{--c:#15803d}.dot.pr,.chip.pr{--c:#c2410c}.dot.fix,.chip.fix{--c:#7c3aed}.dot.tkt,.chip.tkt{--c:#2563eb}
.dot.none,.chip.none{--c:#6b7280}.dot.gap,.chip.gap{--c:#b91c1c}.dot.proto,.chip.proto{--c:#0e7490}
.step{background:var(--paper);border:1px solid var(--rule);border-left:5px solid var(--lane);border-radius:12px;margin-top:20px;overflow:hidden;scroll-margin-top:16px}
.step>header{display:flex;align-items:center;gap:14px;padding:14px 22px;border-bottom:1px solid var(--rule2);background:#f7f8fb}
.num{display:grid;place-items:center;width:32px;height:32px;border-radius:50%;background:var(--lane);color:#fff;font:700 15px var(--sans);flex:none}
.title h2{margin:0;font-size:18px;line-height:1.2}
.title .where{font-size:11.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--lane);font-weight:600}
.chips{margin-left:auto;display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end}
.chip{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;font-weight:600;border-radius:999px;padding:2px 10px;
  color:var(--c);background:color-mix(in srgb,var(--c) 9%,#fff);border:1px solid color-mix(in srgb,var(--c) 35%,#fff)}
.chip .note{font-weight:500;color:var(--ink2)}
.chip .note code{font-size:11px;padding:0 3px}
.step>.body{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:24px;padding:18px 22px 20px}
.step h3{margin:0 0 6px;font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--ink3)}
.text ul{margin:0 0 16px;padding-left:18px}
.text li{margin:3px 0}
.text p{margin:0 0 8px;color:var(--ink2)}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;border-top:1px solid var(--rule2);padding-top:14px}
a.file{text-decoration:none}
a.file code{color:var(--ann);border-color:#c3cdf6;background:#f0f3fe}
.sample .cap{font-size:12.5px;color:var(--ink2);margin-bottom:6px}
.sample pre{margin:0;background:#10141c;color:#d5dcea;border-radius:8px;padding:12px 14px;font:12px/1.6 var(--mono);overflow:auto}
.sample .verb{color:#fbbf24;font-weight:700}.sample .k{color:#93c5fd}.sample .s{color:#a7f3d0}.sample .env{color:#f0abfc}
.gaps{background:var(--paper);border:1px solid var(--rule);border-radius:12px;margin-top:20px;padding:18px 24px}
.gaps h2{margin:0 0 8px;font-size:18px}
.gaps li{margin:6px 0;color:var(--ink2)}
footer{margin-top:24px;font-size:12px;color:var(--ink3)}
@media (max-width:900px){.step>.body{grid-template-columns:1fr}.two{grid-template-columns:1fr}.step>header{flex-wrap:wrap}.chips{margin-left:0;justify-content:flex-start}}
"""


def build() -> str:
    md = SRC.read_text()
    title = re.search(r"^# (.+)$", md, re.M).group(1)
    intro = re.search(r"^Nine steps.*$", md, re.M).group(0)
    paths = re.search(r"^Code paths.*$", md, re.M).group(0)
    steps, gaps = parse(md)
    gap_items = "".join(f"<li>{inline(g)}</li>" for g in gaps)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><main class="doc">
<section class="cover">
  <h1>{html.escape(title)}</h1>
  <p class="by">Drafted by an AI agent (OpenHands) on behalf of John-Mason Shackelford. Built from FLOW.md by src/build_flow.py.</p>
  <p>{inline(intro)}</p>
  <p>{inline(paths)} File names below link to GitHub.</p>
  <div class="links"><a href="FLOW.md">FLOW.md (source)</a><a href="GLOSSARY.md">Glossary</a><a href="GLOSSARY-FIXES.md">What to fix where</a><a href="DRAFTS.md">How the drafts differ</a></div>
  {overview(steps)}
</section>
{''.join(step_card(s) for s in steps)}
<section class="gaps"><h2>What the gaps mean</h2><ul>{gap_items}</ul></section>
<footer>Status colours: merged, open PR, the Fix PR (GLOSSARY-FIXES.md section 1), ticket only, no ticket, known gap, prototype on jpshackelford/factory-overview-cards.</footer>
</main></body></html>
"""


def absolute_doc_links(page: str) -> str:
    """htmlpreview serves the page from another host, so sibling docs need full URLs."""
    return re.sub(r'href="(?!https?:|#)([^"]+)"', lambda m: f'href="{DOCS}{m.group(1)}"', page)


if __name__ == "__main__":
    OUT.write_text(absolute_doc_links(build()))
    print(f"wrote {OUT.relative_to(HERE.parent.parent.parent)}")
