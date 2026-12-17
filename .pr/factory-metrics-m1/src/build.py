#!/usr/bin/env python3
# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Builds the DRAFT 3 card sheets.

Usage: python3 .pr/factory-metrics-m1/src/build.py
Writes: .pr/factory-metrics-m1/metric-card.html and table-card.html
No Chromium needed: charts are drawn in Python as static SVG, and no script ships.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_metric  # noqa: E402
import build_table  # noqa: E402
from cards import TABLE_CSS  # noqa: E402
from kit import page  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent

COMMON = ("<p>Values come from the <code>maven-2</code> run on the revised experiment dashboard "
          "(<code>../factory-metrics/experiment-dashboard-revised.html</code>), so a card number means the same card on both pages. "
          "Chips mark each choice as <b>Decided</b>, <b>Proposed</b> or <b>Open</b>, as in <code>README.md</code>. "
          "A red numbered dot on a card is explained in the table beside it.</p>")

PAGES = {
    "metric-card.html": ("Metric card", build_metric.SHEETS,
                         "<p>The Metric card shows one number from an outcome key, with an optional change row, chart and badge. "
                         "It replaces DRAFT 1's MC-01 to MC-04 and MC-09. 16 of the 21 M1 cards use it.</p>"
                         + COMMON + "<p>Other sheet: <a href=\"table-card.html\">Table card</a>.</p>"),
    "table-card.html": ("Table card", build_table.SHEETS,
                        "<p>The Table card shows the latest <code>table.v1</code> value of an outcome key, with an optional headline. "
                        "It replaces DRAFT 1's MC-06 and MC-08. 5 of the 21 M1 cards use it.</p>"
                        + COMMON + "<p>Other sheet: <a href=\"metric-card.html\">Metric card</a>.</p>"),
}


def main():
    for name, (title, sheets, cover) in PAGES.items():
        body = "".join(fn() for _, _, fn in sheets)
        html = page(f"Factory metric cards: {title} (DRAFT 3)", "DRAFT 3 · M1", cover, body,
                    [(sid, label) for sid, label, _ in sheets])
        html = html.replace("</style>", TABLE_CSS + "</style>", 1)
        (OUT / name).write_text(html)
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
