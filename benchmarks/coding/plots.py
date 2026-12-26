"""Draw the two README comparisons from the measured tool results."""
import json
from math import ceil, floor, log10
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
TOOLS = {"latent": "Latent Context", "rg": "ripgrep", "index": "Code Index MCP", "ast": "ast-grep MCP"}
PROJECTS = {"date-fns": "date-fns", "es-toolkit": "es-toolkit", "prettier": "Prettier", "django": "Django"}

# No canvas fill. Marks use both shape and hue. Solid tones keep the same
# meaning across plots, with text and grid lines following the host theme.
STYLE = """
text{font-family:Geist,Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;fill:#1f2328}
.num{font-variant-numeric:tabular-nums;font-weight:550}
.title{font-weight:650;letter-spacing:-.65px}
.label{font-weight:550}
.note,.tick{fill:#57606a}
.grid{stroke:#808894;stroke-opacity:.26;fill:none}
.rule{stroke:#808894;stroke-opacity:.38;fill:none}
.link{stroke:#89939e;stroke-opacity:.55;fill:none;stroke-width:2}
.latent{color:#008575}
.rg{color:#3079cd}
.index{color:#8561c9}
.ast{color:#bc611b}
.dot{fill:currentColor}
.track{stroke:currentColor;stroke-width:3;stroke-linecap:round;stroke-opacity:.7}
@media (prefers-color-scheme:dark){
text{fill:#e6edf3}
.note,.tick{fill:#a3adba}
.latent{color:#38d5ba}
.rg{color:#64b0ff}
.index{color:#b399ff}
.ast{color:#f6a35e}
}
""".strip()


def axis(maximum):
    unit = 10 ** floor(log10(maximum / 4))
    step = next(k * unit for k in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * unit >= maximum / 4)
    return step * ceil(maximum / step), step


class Plot:
    def __init__(self, width, height, title, description):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            f'<style>{STYLE}</style>',
        ]

    def text(self, x, y, value, size=18, css="", anchor="start"):
        self.lines.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}" class="{css}">{escape(value)}</text>')

    def line(self, x1, y1, x2, y2, css="grid", dash=False):
        stipple = ' stroke-dasharray="3 4"' if dash else ""
        self.lines.append(f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" class="{css}"{stipple}/>')

    def mark(self, x, y, tool, scale=1):
        shapes = {
            "latent": '<circle r="6.5"/>',
            "rg": '<rect x="-6" y="-6" width="12" height="12" rx="1.2"/>',
            "index": '<path d="M0 -8 8 0 0 8 -8 0Z"/>',
            "ast": '<path d="M0 -7.8 7.4 6 -7.4 6Z"/>',
        }
        self.lines.append(f'<g class="dot {tool}" transform="translate({x:.2f} {y:.2f}) scale({scale})">{shapes[tool]}</g>')

    def grid(self, start, width, top, bottom, maximum, step, size=15, below=False):
        for i in range(round(maximum / step) + 1):
            x = start + width * i * step / maximum
            self.line(x, top, x, bottom, "grid", i > 0)
            label = f"{i * step / 1000:g}k" if i and maximum >= 4000 else f"{i * step:g}"
            self.text(x, bottom + 24 if below else top - 12, label, size, "tick", "middle")

    def finish(self):
        return "\n".join(self.lines + ["</svg>", ""])


def indexing(rows, narrow):
    pairs = {repo: [median(r["coldMs"] for r in rows if r["project"] == repo and r["tool"] == TOOLS[key]) / 1000
                    for key in ("latent", "index")] for repo in PROJECTS}
    top, step = axis(max(max(pair) for pair in pairs.values()))
    title = "Index and return a function"
    desc = "Median seconds to start, index a repository and return verified lines. Lower is better. " + " ".join(
        f"{PROJECTS[repo]} took {a:.2f} s with Latent Context and {b:.2f} s with Code Index MCP."
        for repo, (a, b) in pairs.items())
    p = Plot(360, 414, title, desc) if narrow else Plot(960, 356, title, desc)
    p.text(10, 28 if narrow else 34, title, 21 if narrow else 27, "title")
    p.text(10, 51 if narrow else 64, "Cold start  ·  Linux x64  ·  Median seconds" if narrow else
           "Cold start   /   Linux x64   /   6 runs per tool and repository   /   Median seconds, lower is better", 14 if narrow else 17, "note")
    if narrow:
        p.text(10, 70, "6 runs per tool and repository  ·  Lower is better", 14, "note")
        for tool, x in (("latent", 17), ("index", 192)):
            p.mark(x, 100, tool, .87)
            p.text(x + 13, 105, TOOLS[tool], 14, "label")
        p.line(10, 120, 350, 120, "rule")
        x, width = 16, 328
        for i, (repo, values) in enumerate(pairs.items()):
            y = 166 + i * 67
            p.text(10, y - 20, PROJECTS[repo], 15, "label")
            p.line(x, y, x + width, y)
            for j, tool in enumerate(("latent", "index")):
                p.mark(200 + 84 * j, y - 25, tool, .68)
                p.text(263 + j * 86, y - 20, f"{values[j]:.2f} s", 14, "num", "end")
    else:
        x, width = 156, 401
        p.text(10, 111, "Repository", 17, "note")
        for tool, pos in (("latent", 621), ("index", 793)):
            p.mark(pos, 105, tool, .9)
            p.text(pos + 15, 111, TOOLS[tool], 17, "label")
        p.line(10, 128, 950, 128, "rule")
        p.grid(x, width, 128, 344, top, step, 16)
    for i, (repo, pair) in enumerate(pairs.items()):
        y = (166 + i * 67) if narrow else (155 + i * 54)
        left, right = [x + width * value / top for value in pair]
        p.line(left, y, right, y, "link")
        p.mark(left, y, "latent", .89 if narrow else 1)
        p.mark(right, y, "index", .89 if narrow else 1)
        if not narrow:
            p.text(10, y + 6, PROJECTS[repo], 19, "label")
            for j, value in enumerate(pair):
                p.text(746 + j * 194, y + 6, f"{value:.2f} s", 19, "num", "end")
            if i < 3:
                p.line(10, y + 27, 950, y + 27)
    if narrow:
        p.grid(x, width, 377, 380, top, step, 13, below=True)
        p.line(x, 380, x + width, 380, "rule")
    return p.finish()


def repairs(rows, narrow):
    groups = {key: [r for r in rows if r["tool"] == key] for key in TOOLS}
    totals = {key: (sum(r["total"] for r in group), sum(r["ms"] for r in group) / 1000,
                    sum(r["passed"] for r in group)) for key, group in groups.items()}
    title = "Two-file coding tasks"
    desc = "Totals include retries and failed attempts. " + " ".join(
        f"{TOOLS[k]} used {tokens:,} tokens in {secs:.2f} seconds and passed {passed} of 12."
        for k, (tokens, secs, passed) in totals.items())
    p = Plot(360, 426, title, desc) if narrow else Plot(960, 391, title, desc)
    p.text(10, 28 if narrow else 34, title, 21 if narrow else 27, "title")
    p.text(10, 51 if narrow else 64, "3 models  ·  12 attempts per tool" if narrow else
           "3 models   /   12 attempts per tool   /   Totals include retries and failed attempts", 14 if narrow else 17, "note")
    if narrow:
        p.text(10, 70, "Totals include retries and failed attempts", 14, "note")
        p.line(10, 87, 350, 87, "rule")
    else:
        p.text(10, 111, "Tool", 17, "note")
        p.text(224, 111, "Total tokens", 17, "note")
        p.text(553, 111, "Elapsed seconds", 17, "note")
        p.text(948, 111, "Passed", 17, "note", "end")
        p.line(10, 128, 950, 128, "rule")
    for i, (tool, values) in enumerate(totals.items()):
        y = 112 + i * 82 if narrow else 155 + i * 54
        p.mark(17, y - 5 if narrow else y, tool, .9 if narrow else 1)
        p.text(32 if narrow else 36, y if narrow else y + 6, TOOLS[tool], 15 if narrow else 19, "label")
        p.text(349 if narrow else 948, y if narrow else y + 6,
               f"{values[2]} / 12" + (" passed" if narrow else ""), 14 if narrow else 18, "num", "end")
        if i < 3:
            if narrow:
                p.line(10, y + 57, 350, y + 57)
            else:
                p.line(10, y + 27, 950, y + 27)
    for j in (0, 1):
        high, step = axis(max(pair[j] for pair in totals.values()))
        x, width = ((11 + j * 182), 154) if narrow else ((224 + j * 329), 191)
        if not narrow:
            p.grid(x, width, 128, 344, high, step, 15, below=True)
        for i, (tool, values) in enumerate(totals.items()):
            value = values[j]
            y = 151 + i * 82 if narrow else 155 + i * 54
            endpoint = x + width * value / high
            label = f"{value:,}" if j == 0 else f"{value:.2f} s"
            if narrow:
                p.line(x, y, x + width, y)
                p.text(x, y - 13, label + (" tokens" if j == 0 else " elapsed"), 14, "num")
            else:
                p.text(x + 283, y + 6, label, 18, "num", "end")
            p.line(x, y, endpoint, y, "track " + tool)
            p.mark(endpoint, y, tool, .72 if narrow else .9)
    return p.finish()


def render(deep, agents, folder=HERE):
    for key, draw, rows in (("indexing", indexing, deep), ("repairs", repairs, agents)):
        for narrow in (False, True):
            name = key + ("-narrow" if narrow else "") + ".svg"
            (folder / name).write_text(draw(rows, narrow), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    def load(suite):
        return [json.loads(line) for line in (HERE.parent / f"{suite}-v4.2.5.jsonl").read_text(encoding="utf-8").splitlines()]
    render(load("deep"), load("agents"))
