# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""The M1 build order, shared by both card sheets.

A step is new code. It unblocks a card when the card's headline and chart work,
and improves a card already shipped (a change chip, a target badge). Steps are
ordered by the value of the cards they unblock. Code only: ingestion is not a step.
"""
from kit import chip, status, table

SHEET = {"metric": ("Metric card", "metric-card.html"), "table": ("Table card", "table-card.html")}

# (key, name, sheet, lead)
STEPS = [
    ("basics", "Card basics and time chart", "metric",
     "The parts every card needs, and buckets over the window: bars in T and L, a sparkline in S."),
    ("rate", "Rate headline", "metric",
     "The headline is the window total divided by the window length in the rate unit."),
    ("compare", "Compare", "metric",
     "The previous window of the same length, and a change chip coloured by <code>direction</code>."),
    ("tables", "Tables: rows, headline, full width", "table",
     "The latest <code>table.v1</code> value with its headline, and the new W size."),
    ("hour", "Hour bucket", "metric", "Hourly points for a <code>24h</code> window."),
    ("share", "Share bar", "metric",
     "A ratio of one boolean key, or a fraction the automation writes, drawn as a 0 to 100% bar. A ratio also gets an \"x of y\" line."),
    ("compact", "Table bar", "table", "A bar on one numeric column, with a named scale. Row height follows the card size."),
    ("target", "Target", "metric",
     "One target number and a direction, drawn as a badge. A share bar takes the badge's tone."),
]
NO = {key: n for n, (key, *_) in enumerate(STEPS, 1)}

CHIP, BADGE = "change chip", "target badge and bar colour"
# card: (title, sheet, [(step, what it adds)]). The first step unblocks the card.
CARDS = {
    "27": ("Merged PRs per day", "metric", [("basics", None)]),
    "31": ("Tokens per day", "metric", [("basics", None), ("compare", CHIP)]),
    "9": ("PR → merge, median", "metric", [("basics", None), ("compare", CHIP), ("target", "target badge")]),
    "13": ("Cost per merged PR, tokens", "metric", [("basics", None), ("compare", CHIP), ("target", "target badge")]),
    "19": ("Host occupancy", "metric", [("basics", None), ("compare", CHIP)]),
    "14": ("Cost per merged PR, USD", "metric", [("basics", None)]),
    "23": ("Orchestrator tick cadence", "metric", [("basics", None)]),
    "8": ("Throughput, merged PRs / day", "metric", [("rate", None), ("target", "target badge")]),
    "32": ("Active conversations", "table", [("tables", None)]),
    "17": ("Conversations by worker type", "table", [("tables", None)]),
    "20": ("Host CPU / I-O load", "table", [("tables", None)]),
    "28": ("LLM calls per hour", "metric", [("hour", None)]),
    "29": ("Tool calls per hour", "metric", [("hour", None)]),
    "30": ("Tokens per hour", "metric", [("hour", None)]),
    "15": ("Rework rate", "metric", [("share", None), ("target", BADGE)]),
    "25": ("Testing-worker retry rate", "metric", [("share", None), ("target", BADGE)]),
    "12": ("Merge retry rate", "metric", [("share", None), ("target", BADGE)]),
    "21": ("LLM cache hit rate", "metric", [("share", None), ("target", BADGE)]),
    "22": ("Tool-call error rate", "metric", [("share", None), ("target", BADGE)]),
    "16": ("Spend by worker type", "table", [("compact", None)]),
    "18": ("Duration by stage", "table", [("compact", None)]),
}


def unblocks(n):
    return [c for c, (_, _, h) in CARDS.items() if NO[h[0][0]] == n]


def improves(n):
    return [(c, what) for c, (_, _, h) in CARDS.items() for s, what in h[1:] if NO[s] == n]


def complete(c):
    return max(NO[s] for s, _ in CARDS[c][2])


def shown_at(n):
    """Cards a step's artboard draws: the ones it unblocks, then the ones it improves."""
    return unblocks(n) + [c for c, _ in improves(n)]


def pill(n):
    return chip(f"Step {n}", "lvl")


def ref(key):
    n = NO[key]
    return f"{pill(n)} {STEPS[n - 1][1]}"


def _done(c, n):
    done = complete(c)
    return "complete" if done == n else f"complete at step {done}"


def _improves_text(n):
    groups = {}
    for c, what in improves(n):
        groups.setdefault(what, []).append(f"#{c}")
    return "; ".join(f"{what}: {', '.join(cs)}" for what, cs in groups.items())


def order_table(current):
    rows = []
    for n, (key, name, kind, _) in enumerate(STEPS, 1):
        sheet_name, href = SHEET[kind]
        where = sheet_name if kind == current else f'<a href="{href}#step-{key}">{sheet_name}</a>'
        rows.append((pill(n), f"<b>{name}</b>", ", ".join(f"#{c}" for c in unblocks(n)) or "—",
                     _improves_text(n) or "—", where))
    return (f"<p>Each step is code that unblocks cards, improves cards already shipped, or both. "
            f"A card is unblocked when its headline and chart work. Steps are ordered by the value of the cards they unblock. {status('proposed')}</p>"
            + table(["Step", "Work", "Unblocks", "Improves", "Drawn on"], rows)
            + "<ul style='font-size:13px;color:var(--ink2);margin-top:4px'>"
              "<li>A card is unblocked at the first step where its headline and chart work.</li>"
              "<li>A later step can improve a card already shipped: a change chip, a target badge.</li>"
              "<li>A card is complete at the last step that changes it.</li>"
              "<li>The order is about code. Data ingestion (writers, tags, attribution) is a separate track and moves no card.</li>"
              "<li>Colour comes with the target. It is not a reason to move a step.</li></ul>")


def card_table(kind):
    rows = []
    for c, (title, k, history) in CARDS.items():
        if k != kind:
            continue
        later = "<br>".join(f"{ref(s)}: {what}" for s, what in history[1:]) or "—"
        rows.append((f"#{c}", title, ref(history[0][0]), later, pill(complete(c))))
    return ("<h3 style='margin:18px 0 6px;font-size:15px'>When each card is unblocked and complete</h3>"
            + table(["Card", "Title", "Unblocked", "Improved", "Complete"], rows))


def section(n, needs, art):
    key, name, _, lead = STEPS[n - 1]
    ships = table(["", "Cards"], [
        ("Unblocks", " · ".join(f"#{c} ({_done(c, n)})" for c in unblocks(n)) or "No new card"),
        ("Improves", " · ".join(f"#{c} {what} ({_done(c, n)})" for c, what in improves(n)) or "—")])
    return (f'<div class="spec" id="step-{key}" style="grid-template-columns:1fr"><div>'
            f'<div class="stephead">{pill(n)}</div><h3>{name}</h3><p class="lead">{lead}</p>'
            f'{ships}{needs}</div>{art}</div>')


def pointer(n):
    key, name, kind, _ = STEPS[n - 1]
    sheet_name, href = SHEET[kind]
    what = (f"unblocks {', '.join(f'#{c}' for c in unblocks(n))}" if unblocks(n)
            else f"improves {', '.join(f'#{c}' for c, _ in improves(n))}")
    return (f'<div class="spec" style="grid-template-columns:1fr;padding:12px 0"><div style="color:var(--ink3)">'
            f'{pill(n)} <b>{name}</b>: {what}. Drawn on the <a href="{href}#step-{key}">{sheet_name}</a> sheet.'
            f'</div></div>')
