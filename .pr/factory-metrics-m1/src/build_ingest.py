#!/usr/bin/env python3
# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Builds the ingestion sheet: each M1 card, in build order, with how its data gets in.

Usage: python3 .pr/factory-metrics-m1/src/build_ingest.py
Writes: .pr/factory-metrics-m1/ingest.html
Check the keys and writes with check_ingest.py first.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_metric  # noqa: E402
import build_table  # noqa: E402
from cards import TABLE_CSS  # noqa: E402
from ingest_cards import CARDS as INGEST, NOTES_URL  # noqa: E402
from kit import board, chip, esc, page, sheet, table  # noqa: E402
from plan import CARDS, NO, STEPS, pill  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "ingest.html"
TABLES = {"32": build_table.active, "17": build_table.t17, "20": build_table.t20,
          "16": build_table.t16, "18": build_table.t18}
WIDTH = {"S": 276, "T": 276, "L": 552, "W": 552}
PATTERN = {"outcome": "POST", "kv": "KV"}


def resolve(c, field):
    card = INGEST[c]
    if field in card:
        return card[field]
    return resolve(card["same_as"], field) if "same_as" in card else None


def art(c):
    if c in TABLES:
        html = TABLES[c]()
        size = "W" if c == "32" else "T"
    else:
        html = build_metric.draw(c)
        size = build_metric.BASE[c].get("size", "S")
    return board(html, f"#{c} · {size}", style=f"grid-template-columns:{WIDTH[size]}px")


def compact(x):
    return json.dumps(x, ensure_ascii=False)


def body_json(body):
    """One line per value, and one line per table row, so a write reads at a glance."""
    lines = []
    for field, val in body.items():
        if field != "values":
            lines.append(f'  "{field}": {compact(val)}')
            continue
        items = []
        for item in val:
            table_value = item["value"] if isinstance(item["value"], dict) and "rows" in item["value"] else None
            if table_value is None:
                items.append("    " + compact(item))
                continue
            rows = ",\n".join("          " + compact(r) for r in table_value["rows"])
            extra = "".join(f', "{k}": {compact(w)}' for k, w in table_value.items() if k != "rows")
            items.append(f'    {{"key": "{item["key"]}", "type": "json", "value": {{\n        "rows": [\n{rows}\n        ]{extra}}}}}')
        lines.append('  "values": [\n' + ",\n".join(items) + "\n  ]")
    return "{\n" + ",\n".join(lines) + "\n}"


def curl(body):
    data = body_json(body)
    return ('curl -X POST "$AUTOMATION_OUTCOME_URL" \\\n'
            '  -H "Authorization: Bearer $AUTOMATION_OUTCOME_TOKEN" \\\n'
            "  -H \"Content-Type: application/json\" \\\n"
            f"  -d '{data}'")


def kv(method, key, value):
    url = f'"$AUTOMATION_API_URL/v1/kv/{key}"'
    auth = '  -H "Authorization: Bearer $AUTOMATION_KV_TOKEN"'
    if method == "GET":
        return f"curl {url} \\\n{auth}\n# → {{\"key\": \"{key}\", \"value\": \"2026-10-26T12:54:00Z\"}}"
    return (f"curl -X PUT {url} \\\n{auth} \\\n"
            f"  -H \"Content-Type: application/json\" \\\n  -d '{json.dumps(value)}'")


def writes_html(c):
    own = INGEST[c].get("writes")
    if own is None:
        base = INGEST[c]["same_as"]
        while "writes" not in INGEST[base]:
            base = INGEST[base]["same_as"]
        return f'<p class="lead">Written with #{base}. See <a href="#card-{base}">#{base}</a>.</p>'
    out = ""
    for caption, kind, body in own:
        tag = chip(PATTERN[kind], "lvl")
        if body is None:
            out += f'<p class="wcap">{tag} {caption}</p>'
            continue
        code = curl(body) if kind == "outcome" else kv(*body)
        out += f'<p class="wcap">{tag} {caption}</p><pre class="json">{esc(code)}</pre>'
    return out


def keys_html(c):
    keys = INGEST[c].get("keys")
    if keys is None:
        return ""
    rows = []
    for key, d in keys.items():
        bits = [d["type"], d["kind"] if d["type"] == "number" else None, d["reporting"], d.get("grain"), d.get("shape")]
        cols = ", ".join(f'<code>{x["name"]}</code>' for x in d.get("columns", []))
        rows.append((f"<code>{key}</code>", " · ".join(b for b in bits if b), cols or "—"))
    return table(["Key", "Declared as", "Columns"], rows)


def card_html(c):
    title, kind, history = CARDS[c]
    step = NO[history[0][0]]
    sources = resolve(c, "sources")
    src = "<br>".join(f"{label}. {text}" if label else text for label, text in sources)
    facts = "<table class='facts'>" + "".join(
        f"<tr><th>{k}</th><td>{val}</td></tr>"
        for k, val in [("Sources", src), ("Data shape", resolve(c, "shape")), ("Writer", resolve(c, "writer")),
                       ("M1 compromise", resolve(c, "compromise")), ("Read", INGEST[c]["read"])]) + "</table>"
    note = INGEST[c].get("note")
    quote = (f'<blockquote><span>Review notes</span>{esc(note)}</blockquote>') if note else ""
    gaps = INGEST[c].get("gaps") or []
    gap_html = ("<ul class='gaps'>" + "".join(f"<li>{g}</li>" for g in gaps) + "</ul>") if gaps else ""
    same = f' {chip("Same source as #" + INGEST[c]["same_as"])}' if "same_as" in INGEST[c] else ""
    return (f'<div class="icard" id="card-{c}"><div class="ileft">{art(c)}</div><div class="iright">'
            f'<div class="stephead">{pill(step)} {chip(kind.title() + " card")}{same}</div>'
            f'<h3>#{c} {esc(title)}</h3>{facts}{quote}{gap_html}'
            f'<h4>Keys</h4>{keys_html(c) or "<p class=lead>Reads the keys above.</p>"}'
            f'<h4>Writes</h4>{writes_html(c)}</div></div>')


def order():
    by_step = {}
    for c, (_, _, history) in CARDS.items():
        by_step.setdefault(NO[history[0][0]], []).append(c)
    return by_step


def cover():
    rows = [(pill(n), f"<b>{STEPS[n - 1][1]}</b>", " · ".join(f'<a href="#card-{c}">#{c}</a>' for c in cs))
            for n, cs in sorted(order().items())]
    return ("<p>Each card from the revised dashboard, in the build order of README section 2.1. On the left is the card as it "
            "ships in M1. On the right is how its data gets in: the sources, data shape, writer and compromise from README "
            "section 6, the review notes they came from, the keys the factory registers, and the calls that write them.</p>"
            "<p>The calls are what an automation run sends. <code>AUTOMATION_OUTCOME_URL</code> is "
            "<code>/api/automation/v1/outcomes</code>. Each sample was checked against automation <code>main</code> plus PR #901 "
            "with <code>src/check_ingest.py</code>. Names follow <a href=\"../factory-metrics/GLOSSARY.md\">GLOSSARY.md</a>. "
            "The steps from declaration to card are on the <a href=\"../factory-metrics/flow.html\">flow page</a>.</p>"
            f"<p>The quotes are John-Mason's notes from the <a href=\"{NOTES_URL}\">review conversation</a> of Dec 16. "
            "Cards without a quote were not named in the notes.</p>"
            + table(["Step", "Work", "Cards it unblocks"], rows)
            + "<p><b>POST</b> writes an outcome fact. <b>KV</b> reads or writes the KV store. "
              "Rules every write follows:</p><ul class='gaps'>"
              "<li>A key reported for each event takes <code>effective_at</code> and <code>dedupe_key</code>. A key reported by "
              "period takes <code>period</code> only. So one submission holds keys of one kind.</li>"
              "<li>A second submission with the same key and <code>dedupe_key</code> is ignored. For a period, the latest report "
              "for the same automation, period and dimensions wins.</li>"
              "<li>A <code>table.v1</code> value has at most 8 columns and 20 rows. A cell is a value, or "
              "<code>{v, f, href}</code>.</li>"
              "<li>Workers only write new events or complete values. Only the orchestrator keeps state between writes "
              "(README section 6.1).</li></ul>")


CSS = """
.icard{display:grid;grid-template-columns:600px minmax(0,1fr);gap:28px;padding:22px 0;border-top:1px solid var(--rule2)}
.icard:first-child{border-top:0;padding-top:0}
.ileft{position:sticky;top:12px;align-self:start}
.iright h3{margin:6px 0 10px;font-size:16px}
.iright h4{margin:16px 0 6px;font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink3)}
.iright blockquote{margin:12px 0;padding:10px 14px;border-left:3px solid #7c5cff;background:#f6f4ff;color:var(--ink2);font-size:13px;border-radius:0 6px 6px 0}
.iright blockquote span{display:block;font:600 10.5px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:#6a4fd8;margin-bottom:4px}
.gaps{margin:8px 0;padding-left:18px;font-size:13px;color:var(--ink2)}
.gaps li{margin:3px 0}
.wcap{margin:12px 0 0;font-size:13px}
.iright pre.json{font-size:11px;white-space:pre;overflow-x:auto}
.facts{width:100%;border-collapse:collapse;font-size:13px}
.facts th{width:120px;text-align:left;vertical-align:top;font-weight:500;color:var(--ink3);padding:7px 10px 7px 0;border-top:1px solid var(--rule2)}
.facts td{padding:7px 0;border-top:1px solid var(--rule2);color:var(--ink)}
.facts tr:first-child th,.facts tr:first-child td{border-top:0}
"""


def main():
    body = "".join(
        sheet(f"{n:02d}", f"step-{STEPS[n - 1][0]}", STEPS[n - 1][1], f"Step {n} · {STEPS[n - 1][3]}",
              "".join(card_html(c) for c in cs))
        for n, cs in sorted(order().items()))
    toc = [(f"step-{STEPS[n - 1][0]}", f"{n:02d} {STEPS[n - 1][1]}") for n in sorted(order())]
    html = page("Factory metric cards: how each card's data gets in (DRAFT 3)", "DRAFT 3 · M1", cover(), body, toc)
    html = html.replace(chip("Card sheet"), chip("Ingestion sheet"), 1)
    html = html.replace("</style>", TABLE_CSS + CSS + "</style>", 1)
    OUT.write_text(html)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
