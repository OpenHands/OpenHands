# DRAFT 3: see ../../factory-metrics/DRAFTS.md for how the drafts differ.
"""Card renderers for the DRAFT 3 sheets, built on DRAFT 1's .mc markup.

`p` maps a part name to a pin number. A pinned part shows a red numbered dot,
which the sheet's field table explains.
"""
from kit import pin


def _p(p, part):
    return pin(p[part]) if p and part in p else ""


def mc(title, value, unit="", link=False, delta=None, tone="", compare=None, viz="",
       foot_l=None, foot_l_tone="", foot_r=None, size="S", n=None, p=None, style="",
       compare_dim=False, foot_style=""):
    """One Metric card. `delta` and `compare` make the change row; `foot_l` is
    the badge slot (target or change), `foot_r` the n / as_of text."""
    chev = f'<span class="chev">{_p(p, "link")}›</span>' if link else ""
    unit_html = f"<small>{unit}{_p(p, 'unit')}</small>" if unit else ""
    dl = ""
    if delta or compare:
        chip_html = f'<span class="b {tone}">{delta}</span>{_p(p, "delta")}' if delta else ""
        cmp_style = ' style="color:var(--dim)"' if compare_dim else ""
        cmp_html = f'<span class="m"{cmp_style}>{compare}</span>{_p(p, "compare")}' if compare else ""
        dl = f'<div class="dl">{chip_html}{cmp_html}</div>'
    viz_html = (f'<div class="viz" style="margin-top:8px;position:relative;flex:1 1 auto;display:flex;flex-direction:column;justify-content:flex-start">'
                f'{viz}{_p(p, "viz")}</div>') if viz else ""
    foot = ""
    if foot_l or foot_r:
        left = f'<span class="b {foot_l_tone}">{foot_l}</span>{_p(p, "foot_l")}' if foot_l else "<span></span>"
        right = f'<span class="m">{foot_r}</span>{_p(p, "foot_r")}' if foot_r else ""
        foot = f'<div class="foot" style="{foot_style}"><span>{left}</span><span>{right}</span></div>'
    num_attr = f' data-n="{n}"' if n else ""
    cls = "mc link" if link else "mc"
    return (f'<div class="{size}" style="{style}"><div{num_attr} class="{cls}" style="height:100%">'
            f'<div class="t"><span class="tx">{title}</span>{_p(p, "title")}</div>'
            f'<div class="v">{value}{unit_html}{_p(p, "value")}{chev}</div>'
            f'{dl}{viz_html}{foot}</div></div>')


def share(pct, tone=""):
    return (f'<div class="track" style="margin-top:4px"><i class="{tone}" style="width:{pct}%"></i></div>')


def table_card(title, value=None, unit="", rows_html="", foot_l=None, foot_r=None, size="T", n=None,
               p=None, link=False, style=""):
    """One Table card. `rows_html` is the body (a .convtbl table or .brow rows)."""
    chev = f'<span class="chev">{_p(p, "link")}›</span>' if link else ""
    head = ""
    if value is not None:
        unit_html = f"<small>{unit}{_p(p, 'unit')}</small>" if unit else ""
        head = f'<div class="v">{value}{unit_html}{_p(p, "value")}{chev}</div>'
    foot = ""
    if foot_l or foot_r:
        left = f'<span class="m">{foot_l}</span>{_p(p, "foot_l")}' if foot_l else "<span></span>"
        right = f'<span class="m">{foot_r}</span>{_p(p, "foot_r")}' if foot_r else ""
        foot = f'<div class="foot"><span>{left}</span><span>{right}</span></div>'
    num_attr = f' data-n="{n}"' if n else ""
    return (f'<div class="{size}" style="{style}"><div{num_attr} class="mc{" link" if link else ""}" style="height:100%">'
            f'<div class="t"><span class="tx">{title}</span>{_p(p, "title")}</div>{head}'
            f'<div class="viz tviz" style="margin-top:10px;display:grid;position:relative">{rows_html}{_p(p, "rows")}</div>'
            f'{foot}</div></div>')


TABLE_CSS = """
.convtbl{width:100%;border-collapse:collapse;table-layout:fixed;font-size:12px;font-variant-numeric:tabular-nums}
.convtbl th{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);font-weight:500;text-align:left;padding:0 8px 6px 0;border-bottom:1px solid var(--border-subtle)}
.convtbl td{padding:0 8px 0 0;height:29px;border-bottom:1px solid var(--border-subtle);color:var(--content);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.convtbl tr:last-child td{border-bottom:0}
.convtbl td.dim{color:var(--dim)}
.convtbl td.r,.convtbl th.r{text-align:right;padding-right:0}
.convtbl a{font-family:var(--mono);color:var(--info-fg);text-decoration:none}
.convtbl tr.muted td{color:var(--dim)}
.mc .viz>.pinref{position:absolute;right:0;top:0}
.mc .tviz>.pinref{right:auto;left:-20px;top:-1px}
.mc .tviz{overflow:visible}
.mc .v small{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.cbar{display:inline-block;height:6px;border-radius:3px;background:color-mix(in srgb,var(--primary) 75%,transparent);vertical-align:middle}
.ctrk{display:block;height:6px;border-radius:3px;background:var(--raised);position:relative}
.ctrk i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:color-mix(in srgb,var(--primary) 75%,transparent)}
"""


def rows_table(columns, rows, compact=False, bar_col=None, flag_col=None, muted=()):
    """A table body. columns: [(title, align, width or None)]. With bar_col, that
    column's numbers also draw a bar scaled to its largest value."""
    head = "".join(f'<th class="{"r" if a == "r" else ""}"{f" style=\"width:{w}\"" if w else ""}>{t}</th>'
                   for t, a, w in columns)
    hi = max(r[bar_col][0] for r in rows) if bar_col is not None else None
    body = ""
    for i, r in enumerate(rows):
        cells = ""
        for j, ((t, a, w), cell) in enumerate(zip(columns, r)):
            if j == bar_col:
                v, txt = cell
                cells += f'<td><span class="ctrk"><i style="width:{v / hi * 100:.0f}%"></i></span></td><td class="r">{txt}</td>'
                continue
            if j == flag_col:
                cells += f'<td>{f"<span class=\"b n\">{cell}</span>" if cell else ""}</td>'
                continue
            cls = "r" if a == "r" else ("dim" if cell in ("—", "") else "")
            cells += f'<td class="{cls}">{cell if cell != "" else "—"}</td>'
        body += f'<tr class="{"muted hatch" if i in muted else ""}">{cells}</tr>'
    if bar_col is not None:
        t, a, w = columns[bar_col]
        head = head.replace(f'<th class="{"r" if a == "r" else ""}"{f" style=\"width:{w}\"" if w else ""}>{t}</th>',
                            f'<th>{t}</th><th class="r" style="width:60px">value</th>', 1)
    rh = "height:24px" if compact else ""
    style = f'<style>.cmp td{{{rh}}}</style>' if compact else ""
    return f'{style}<table class="convtbl{" cmp" if compact else ""}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
