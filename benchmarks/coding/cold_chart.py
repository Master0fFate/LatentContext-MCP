"""Draw the release chart from the recorded stdio replies. Run from any directory."""
import json
from math import ceil
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parents[1]
data = [json.loads(row) for row in (base / "cold-v4.2.3.jsonl").read_text().splitlines()]
projects = {"date-fns": "date-fns", "es-toolkit": "es-toolkit", "prettier": "Prettier", "django": "Django"}
versions = ("4.2.0", "4.2.2", "4.2.3")
light, muted, gray, blue, mint = "#ededed", "#adadad", "#b2b2b2", "#70b8ff", "#52e0b5"
colors = (gray, blue, mint)
marks = ('<path d="M0 -8L8 0L0 8L-8 0Z"/>', '<rect x="-6" y="-6" width="12" height="12" rx="1"/>', '<circle r="7"/>')
samples = {}
for key in projects:
    rows = [r for r in data if r["project"] == key]
    assert len({(r["indexedFiles"], r["indexedSymbols"], str(r["hits"])) for r in rows if r["version"] != "4.2.0"}) == 1
    for v in versions:
        group = [r for r in rows if r["version"] == v]
        assert sorted(r["trial"] for r in group) == list(range(1, 7))
        samples[key, v] = median(r["firstMs"] for r in group) / 1000
limit = ceil(max(samples.values()) / 4) * 4
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="448" viewBox="0 0 1120 448" role="img">',
       '<title>Median time from launch to the first exact lookup in seconds</title>',
       '<rect x="1" y="1" width="1118" height="446" rx="17" fill="#090909" stroke="#333"/>',
       '<g font-family="Geist, Inter, Arial, sans-serif">']


def text(x, y, value, size=17, color=muted, weight=400, align="start", mono=False):
    font = ' font-family="Geist Mono, Consolas, monospace"' if mono else ''
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-size="{size}" '
               f'font-weight="{weight}"{font}>{value}</text>')


def mark(x, y, i):
    svg.append(f'<g transform="translate({x:.1f} {y})" fill="{colors[i]}" stroke="#090909" stroke-width="1.5">{marks[i]}</g>')


text(32, 50, "Cold start to first exact lookup", 28, light, 600)
text(1088, 48, "Median seconds  ·  Lower is better", 17, align="end")
svg.append('<path d="M1 78H1119 M1 381H1119" stroke="#333"/>')
for i in range(5):
    x = 181 + i * 109
    text(x, 118, f"{i*limit//4}s", 15, align="middle", mono=True)
    svg.append(f'<path d="M{x} 137V357" stroke="#292929" stroke-dasharray="3 4"/>')
for i, version in enumerate(versions):
    mark(669 + 106*i, 112, i)
    text(684 + 106*i, 118, f"v{version}", 16, colors[i], 500)
text(1087, 118, "vs v4.2.2", 16, align="end")
for j, (key, name) in enumerate(projects.items()):
    y = 160 + j*58
    text(32, y+7, name, 19, light, 500)
    times = [samples[key, version] for version in versions]
    dots = [181 + 436*t/limit for t in times]
    svg.append(f'<path d="M{min(dots):.1f} {y}H{max(dots):.1f}" stroke="#666" stroke-width="2"/>')
    for i, t in enumerate(times):
        mark(dots[i], y, i)
        text(734 + i*106, y+7, f"{t:.2f}", 19, colors[i], 500, "end", True)
    text(1088, y+7, f"−{100*(1-times[2]/times[1]):.1f}%", 19, mint, 600, "end", True)
text(32, 422, "6 fresh processes per build and project  ·  Linux x64  ·  Full MCP profile", 16)
text(1088, 422, "LATENT CONTEXT", 15, light, 600, "end", True)
svg.append("</g></svg>")
(base / "coding" / "cold.svg").write_text("\n".join(svg) + "\n")
