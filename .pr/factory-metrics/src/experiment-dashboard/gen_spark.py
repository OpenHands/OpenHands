# DRAFT 1: see ../../DRAFTS.md for how the drafts differ.
import json

def spark_svg(values, width=330, height=32, prev=None, aria="Trend"):
    n = len(values)
    lo, hi = min(values), max(values)
    rng = (hi - lo) or 1
    pad = 3
    def pt(i, v):
        x = pad + i * (width - 2*pad) / (n - 1) if n > 1 else width/2
        y = pad + (1 - (v - lo) / rng) * (height - 2*pad)
        return x, y
    pts = [pt(i, v) for i, v in enumerate(values)]
    poly = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    last_x, last_y = pts[-1]
    prev_poly = ""
    if prev:
        ppts = [pt(i, v) for i, v in enumerate(prev)]
        prev_poly_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in ppts)
        prev_poly = f'<polyline points="{prev_poly_str}" fill="none" stroke="#7e8a9e" stroke-width="1" stroke-dasharray="3 3"></polyline>'
    svg = (f'<svg class="spark" viewBox="0 0 {width} {height}" preserveAspectRatio="none" '
           f'role="img" aria-label="{aria}">{prev_poly}'
           f'<polyline points="{poly}" fill="none" stroke="currentColor" stroke-width="1.5" '
           f'stroke-linejoin="round" stroke-linecap="round"></polyline>'
           f'<circle cx="{last_x:.2f}" cy="{last_y:.2f}" r="3" fill="currentColor"></circle></svg>')
    return svg

def bars_svg(values, width=510, height=128, labels=None):
    n = len(values)
    lo, hi = 0, max(values)
    gap = 4
    bw = (width - gap * (n-1)) / n
    bars = []
    base = height - 18
    top_pad = 6
    usable = base - top_pad
    for i, v in enumerate(values):
        h = usable * (v / hi) if hi else 0
        x = i * (bw + gap)
        y = base - h
        bars.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bw:.2f}" height="{h:.2f}" rx="2" fill="rgba(255,255,255,.7)"></rect>')
    axis = f'<line x1="0" x2="{width}" y1="{base}" y2="{base}" stroke="#383f50" stroke-width="1"></line>'
    labeltxt = ""
    if labels:
        labeltxt = (f'<text x="0" y="{height}" fill="#7e8a9e" font-size="10">{labels[0]}</text>'
                    f'<text x="{width}" y="{height}" text-anchor="end" fill="#7e8a9e" font-size="10">{labels[1]}</text>')
    return f'<svg class="bars" style="display:block;width:100%;height:{height}px" viewBox="0 0 {width} {height}" role="img">{axis}{"".join(bars)}{labeltxt}</svg>'

if __name__ == "__main__":
    pass
