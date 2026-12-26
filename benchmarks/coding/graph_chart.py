"""Validate the v4.2.4 trials and render the README charts and offline report."""
import argparse
import json
from itertools import permutations
from math import ceil, floor, log10
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

from cold import PROJECTS
from deep import PEER, RANGES

BASE = Path(__file__).resolve().parents[1]
OS = {"linux-x64": "Linux x64", "macos-arm64": "macOS arm64", "windows-x64": "Windows x64"}
NAMES = {"date-fns": "date-fns", "es-toolkit": "es-toolkit", "prettier": "Prettier", "django": "Django"}
VERSIONS = ("4.2.2", "4.2.3", "4.2.4")


def summaries(rows):
    assert len(rows) == len(OS) * len(NAMES) * len(VERSIONS) * 9
    stats = {}
    for name in NAMES:
        assert len({(r["graphSha256"], str(r["hits"])) for r in rows if r["project"] == name}) == 1
    for system in OS:
        for name, (revision, query, required) in PROJECTS.items():
            project = [r for r in rows if r["platform"] == system and r["project"] == name]
            assert len({(r["graphSha256"], str(r["hits"]), r["indexedFiles"], r["indexedSymbols"],
                         r["references"], r["trackedFiles"]) for r in project}) == 1
            assert all(r["revision"] == revision and r["query"] == query for r in project)
            assert required in [hit[0] for hit in project[0]["hits"]]
            for scenario, count in (("lookup-source", 6), ("source", 3)):
                series = [r for r in project if r["scenario"] == scenario]
                orders = []
                for i in range(1, count+1):
                    trial = sorted((r for r in series if r["trial"] == i), key=lambda r: r["position"])
                    assert [r["position"] for r in trial] == [1, 2, 3]
                    orders.append(tuple(r["version"] for r in trial))
                if count == 6:
                    assert set(orders) == set(permutations(VERSIONS))
                for v in VERSIONS:
                    runs = [r for r in series if r["version"] == v]
                    assert sorted(r["position"] for r in runs) == sorted([1, 2, 3] * (count // 3))
                    for key in ["indexMs", "graphResponseMs", "warmMeanMs"] + (["firstMs"] if count == 6 else []):
                        stats[system, name, scenario, key, v] = median(r[key] for r in runs)
    return stats


def scale(max_value):
    unit = 10 ** floor(log10(max_value/4))
    step = next(v * unit for v in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if v * unit >= max_value/4)
    return step, ceil(max_value/step)


def draw(stats, peer=False):
    width, height = (1280, 398) if peer else (1280, 838)
    bg, line = "#0a0a0a", "#292929"
    muted, bright, before, after = "#aaa", "#fafafa", "#b4b4b4", "#58e5bc"
    heading = "Index and return a function body" if peer else "Cold startup"
    desc = ("Code Index MCP and Latent Context each build their full index and return the same verified source lines." if peer else
            "Time to the first exact lookup, then to the full graph source reply. Each row compares 4.2.3 with 4.2.4.")
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{heading}</title>',
        f'<desc id="description">{desc} Median of six fresh launches in seconds. Lower is better.</desc>',
        f'<rect x="1" y="1" width="{width-2}" height="{height-2}" rx="16" fill="{bg}" stroke="#333"/>',
        '<g font-family="Geist, Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
    ]

    def text(x, y, value, size=17, fill=muted, weight=400, align="start", mono=False):
        font = ' font-family="Geist Mono, SFMono-Regular, Consolas, monospace"' if mono else ""
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{fill}" font-weight="{weight}"{font}>{escape(str(value))}</text>')

    def line_to(x1, y1, x2, y2, stroke=line, thick=1):
        svg.append(f'<path d="M{x1:.1f} {y1}L{x2:.1f} {y2}" stroke="{stroke}" stroke-width="{thick}"/>')

    def dot(x, y, current):
        if current:
            svg.append(f'<circle cx="{x:.1f}" cy="{y}" r="6.4" fill="{after}" stroke="{bg}" stroke-width="1.5"/>')
        else:
            svg.append(f'<rect x="{x-4.9:.1f}" y="{y-4.9:.1f}" width="9.8" height="9.8" rx="1.2" fill="{bg}" stroke="{before}" stroke-width="2"/>')

    text(32, 48, heading, 30, bright, 600)
    subtitle = "Six launches per tool on Linux x64" if peer else "Six fresh indexes per version"
    text(32, 79, f"Median seconds from launch  ·  {subtitle}  ·  Lower is better", 18)
    legend = [(892, "Code Index MCP"), (1087, "Latent Context")] if peer else [(1025, "v4.2.3"), (1150, "v4.2.4")]
    for i, (x, label) in enumerate(legend):
        dot(x, 49, bool(i))
        text(x+17, 55, label, 18, after if i else before, 500)
    line_to(0, 106, width, 106)
    text(32, 144, "Repository", 18, bright, 550)
    panels = [(221, "coldMs", "Full index and source")] if peer else [
        (221, "firstMs", "First exact lookup"), (753, "graphResponseMs", "Full graph and source")]
    systems = {"linux-x64": "Linux x64"} if peer else OS
    length = 776 if peer else 244
    for x, key, label in panels:
        text(x, 144, label, 19, bright, 550)
        text(x+length+245, 144, "Change", 16, muted, 500, "end")
    if not peer:
        line_to(730, 107, 730, height-28)
    for k, (system, title) in enumerate(systems.items()):
        y = 187+k*217
        if k:
            line_to(32, y-29, width-32, y-29)
        text(32, y, title, 18, bright, 600)
        for i, name in enumerate(NAMES):
            text(32, y+43+i*41, NAMES[name], 18, "#c8c8c8")
        for x, key, _ in panels:
            def times(target, name):
                if peer:
                    return [stats[name, tool]/1000 for tool in ("Code Index MCP", "Latent Context")]
                return [stats[target, name, "lookup-source", key, v]/1000 for v in VERSIONS[1:]]
            values = [times(system, name) for name in NAMES]
            tick, n = scale(max(max(times(os, name)) for os in systems for name in NAMES))
            for i in range(n+1):
                at = x+length*i/n
                text(round(at), y, f"{i*tick:g}", 15, muted, 400, "middle", True)
                line_to(at, y+13, at, y+180)
            for i, (old, new) in enumerate(values):
                yy = y+37+i*41
                a, b = [x+v/(tick*n)*length for v in (old, new)]
                gap = 6 if abs(a - b) < 14 else 0
                line_to(a, yy-gap, b, yy+gap, "#666", 2)
                dot(a, yy-gap, False)
                dot(b, yy+gap, True)
                text(x+length+77, yy+6, f"{old:.2f}", 17, before, 400, "end", True)
                text(x+length+92, yy+6, "→", 16, muted, 400, "middle")
                text(x+length+156, yy+6, f"{new:.2f}", 17, bright, 500, "end", True)
                delta = (new/old-1)*100
                text(x+length+245, yy+6, f"{delta:+.1f}%".replace("-", "−"), 17,
                     after if delta < 0 else "#f5b769", 500, "end", True)
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg)+"\n"


def peer_summaries(rows):
    assert len(rows) == 48
    stats = {}
    for name in NAMES:
        project = [r for r in rows if r["project"] == name]
        assert len({(r["bodySha256"], r["file"], r["startLine"], r["endLine"]) for r in project}) == 1
        revision, query, required = PROJECTS[name]
        assert all((r["revision"], r["query"], r["file"]) == (revision, query, required) for r in project)
        assert all((r["startLine"], r["endLine"]) == RANGES[name] for r in project)
        assert all(r["toolRevision"] == PEER if r["tool"] == "Code Index MCP" else r["version"] == "4.2.4"
                   for r in project)
        assert len({(r["trial"], r["position"]) for r in project}) == 12
        for tool in ("Code Index MCP", "Latent Context"):
            group = [r for r in project if r["tool"] == tool]
            assert sorted(r["trial"] for r in group) == list(range(1, 7))
            assert sorted(r["position"] for r in group) == [1, 1, 1, 2, 2, 2]
            stats[name, tool] = median(r["coldMs"] for r in group)
    return stats


def write_report(destination, cold, peers):
    restarts = load("restart")
    assert len(restarts) == 144
    for system in OS:
        for name, (revision, query, _) in PROJECTS.items():
            group = [r for r in restarts if r["platform"] == system and r["project"] == name]
            assert len({(r["trial"], r["position"]) for r in group}) == 12
            ref = next(r for r in cold if r["platform"] == system and r["project"] == name)
            for r in group:
                assert r["revision"] == revision and r["query"] == query
                assert r["cold"]["parsed"] == ref["parsed"] and r["restart"]["parsed"] == 0
                assert all(r[k] == ref[k] for k in ("indexedFiles", "indexedSymbols"))
                if system == "linux-x64":
                    assert r["cold"]["cpuMs"] > 0 and r["cold"]["peakKiB"] > 0
            for version in VERSIONS[1:]:
                part = [r for r in group if r["version"] == version]
                assert sorted(r["trial"] for r in part) == list(range(1, 7))
                assert sorted(r["position"] for r in part) == [1, 1, 1, 2, 2, 2]
    template = (BASE / "coding/indexing-v4.2.4.html.in").read_text(encoding="utf-8")
    assert template.count("BENCHMARK_DATA") == 1
    data = json.dumps(dict(cold=cold, other=peers, cache=restarts), separators=(",", ":"))
    destination.write_text(template.replace("BENCHMARK_DATA", data.replace("<", "\\u003c")), encoding="utf-8")


def load(suite):
    path = BASE / f"{suite}-v4.2.4.jsonl"
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Also write a self-contained HTML report")
    args = parser.parse_args()
    data = load("cold")
    peers = load("deep")
    (BASE / "coding/graph.svg").write_text(draw(summaries(data)), encoding="utf-8")
    (BASE / "coding/deep.svg").write_text(draw(peer_summaries(peers), peer=True), encoding="utf-8")
    if args.report:
        write_report(args.report, data, peers)
