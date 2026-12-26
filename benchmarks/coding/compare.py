"""Validate the v4.2.5 measurements and generate the README images and offline tables."""
import argparse
from collections import Counter
from itertools import permutations, product
import json
from math import isfinite
from pathlib import Path
from statistics import median

from cold import PROJECTS
from deep import PEER, RANGES
from sessions import signature
import plots

BASE = Path(__file__).resolve().parents[1]
OS = {"linux-x64": "Linux x64", "macos-arm64": "macOS arm64", "windows-x64": "Windows x64"}
VERSIONS = ("4.2.3", "4.2.4", "4.2.5")
MODELS = {"qwen": "Qwen3 4B", "coder": "Qwen2.5 Coder 3B", "lfm": "LFM2.5 1.2B"}
TASKS = {"rounding": "date-fns", "averages": "es-toolkit", "ordering": "date-fns", "totals": "es-toolkit"}


def load(suite, version="4.2.5"):
    path = BASE / f"{suite}-v{version}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def order(rows, trials, column="version", choices=VERSIONS):
    assert len(rows) == len(choices) * trials
    sequences = []
    for n in range(1, trials + 1):
        attempt = sorted((r for r in rows if r["trial"] == n), key=lambda r: r["position"])
        assert [r["position"] for r in attempt] == list(range(1, len(choices) + 1))
        sequences.append(tuple(r[column] for r in attempt))
    expected = list(permutations(choices))
    assert Counter(sequences) == Counter(expected * (trials // len(expected)))


def positive(row, *keys):
    assert all(isfinite(row[k]) and row[k] > 0 for k in keys)


def check_graphs(cold, restart, sessions):
    combinations = len(OS) * len(PROJECTS) * len(VERSIONS)
    assert len(cold) == (24 + 12) * combinations
    assert len(restart) == len(sessions) == 12 * combinations
    historical = load("cold", "4.2.4")
    for repo, (revision, query, required) in PROJECTS.items():
        prior = next(r for r in historical if r["project"] == repo and r["version"] == "4.2.4")
        assert required in {hit[0] for hit in prior["hits"]}
        distinct = [r for r in sessions if r["project"] == repo]
        assert len({r["queriesSha256"] for r in distinct}) == 1
        assert len({r["resultsSha256"] for r in distinct}) == 1
        for system in OS:
            def local(rows):
                return [r for r in rows if r["project"] == repo and r["platform"] == system]

            fresh, pairs = local(cold), local(restart)
            order([r for r in fresh if r["scenario"] == "lookup-source"], 24)
            order([r for r in fresh if r["scenario"] == "source"], 12)
            order(pairs, 12)
            long_runs = local(sessions)
            order(long_runs, 12)
            queries, = (r["queries"] for r in long_runs if "queries" in r)
            assert len(queries) == len({path for _, path in queries}) == 32
            expected = signature(queries)
            for r in long_runs:
                assert r["revision"] == revision and r["graphSha256"] == prior["graphSha256"]
                assert r["requests"] == 72 and r["queriesSha256"] == expected
                positive(r, "elapsedMs", "firstMs", "subsequentMs")
                assert abs(r["elapsedMs"] - r["firstMs"] - r["subsequentMs"]) < 0.002
            for r in fresh + pairs:
                assert r["revision"] == revision and r["query"] == query
                assert all(r[k] == prior[k] for k in ("indexedFiles", "indexedSymbols"))
            for r in fresh:
                assert all(r[k] == prior[k] for k in ("hits", "graphSha256", "trackedFiles", "parsed", "references"))
                positive(r, "indexMs", "graphResponseMs", "warmMeanMs")
                if r["scenario"] == "lookup-source":
                    assert isinstance(r["early"], bool)
                    assert 0 < r["firstMs"] <= r["graphResponseMs"]
            for r in pairs:
                seed, resumed = r["cold"], r["restart"]
                assert seed["parsed"] == prior["parsed"] and resumed["parsed"] == 0
                assert seed["answersSha256"] == resumed["answersSha256"]
                assert seed["snapshotBytes"] == resumed["snapshotBytes"] > 0
                for phase in (seed, resumed):
                    assert 0 < phase["initMs"] <= phase["firstMs"] <= phase["graphResponseMs"]
                    if system == "linux-x64":
                        positive(phase, "cpuMs", "peakKiB")


def check_tools(deep, agents):
    assert len(deep) == len(agents) == 48
    bodies = {r["project"]: r["bodySha256"] for r in load("deep", "4.2.4")}
    for repo, (revision, query, file) in PROJECTS.items():
        rows = [r for r in deep if r["project"] == repo]
        order(rows, 6, "tool", ("Latent Context", "Code Index MCP"))
        assert {r["bodySha256"] for r in rows} == {bodies[repo]}
        for r in rows:
            assert r["revision"] == revision and r["query"] == query and r["file"] == file
            assert (r["startLine"], r["endLine"]) == RANGES[repo]
            if r["tool"] == "Latent Context":
                assert r["version"] == VERSIONS[-1]
            else:
                assert r["toolRevision"] == PEER
            positive(r, "coldMs", "warmMeanMs", "indexedFiles")
    assert {(r["model"], r["task"], r["tool"]) for r in agents} == set(product(MODELS, TASKS, plots.TOOLS))
    for r in agents:
        assert r["project"] == TASKS[r["task"]] and isinstance(r["passed"], bool)
        assert r["total"] == r["input"] + r["output"]
        for label, key in (("input", "prompt_tokens"), ("output", "completion_tokens"), ("total", "total_tokens")):
            assert r[label] == sum(turn["usage"][key] for turn in r["turns"])
        positive(r, "ms", "total", "lookupMs", "chars")
        assert 0 <= r["startupMs"] + r["lookupMs"] <= r["ms"]
        assert 2 <= len(r["turns"]) <= 4


def collect():
    cold, restart, deep, agents, sessions = map(load, ("cold", "restart", "deep", "agents", "sessions"))
    check_graphs(cold, restart, sessions)
    check_tools(deep, agents)
    return cold, restart, deep, agents, sessions


def sample_data(cold, restart, deep, agents, sessions):
    # Retain individual round times. Tables recompute medians in the browser.
    groups = []
    for system, repo in product(OS, PROJECTS):
        series = {}
        for version in VERSIONS:
            def series_for(rows, scenario=None):
                return sorted((r for r in rows if r["platform"] == system and r["project"] == repo
                               and r["version"] == version and (scenario is None or r["scenario"] == scenario)),
                              key=lambda r: r["trial"])

            pairs = series_for(restart)
            long_runs = series_for(sessions)
            fresh = series_for(cold, "lookup-source")
            direct = series_for(cold, "source")
            series[version] = {
                "restart": [r["restart"]["firstMs"] for r in pairs],
                "restored": [r["restart"]["graphResponseMs"] for r in pairs],
                "session": [r["elapsedMs"] for r in long_runs],
                "subsequent": [r["subsequentMs"] for r in long_runs],
                "cold": [r["firstMs"] for r in fresh],
                "full": [r["graphResponseMs"] for r in fresh],
                "index": [r["indexMs"] for r in fresh],
                "direct": [r["graphResponseMs"] for r in direct],
                "warm": [r["warmMeanMs"] for r in fresh],
                "snapshot": [r["restart"]["snapshotBytes"] / 1048576 for r in pairs],
            }
            if system == "linux-x64":
                series[version].update(rss=[r["restart"]["peakKiB"] / 1024 for r in pairs],
                                       cpu=[r["restart"]["cpuMs"] for r in pairs],
                                       buildRss=[r["cold"]["peakKiB"] / 1024 for r in pairs],
                                       buildCpu=[r["cold"]["cpuMs"] for r in pairs])
        groups.append(dict(os=system, repo=repo, series=series))
    peers = []
    for repo in PROJECTS:
        series = {}
        for tool in ("Code Index MCP", "Latent Context"):
            matches = sorted((r for r in deep if r["tool"] == tool and r["project"] == repo), key=lambda r: r["trial"])
            series[tool] = dict(body=[r["coldMs"] for r in matches], repeat=[r["warmMeanMs"] for r in matches])
        peers.append(dict(os="linux-x64", repo=repo, series=series))
    compact = [{k: r[k] for k in ("tool", "model", "task", "project", "passed", "ms", "total", "input", "output")}
               for r in agents]
    return dict(groups=groups, peers=peers, agents=compact, platforms=OS, models=MODELS, repos=plots.PROJECTS,
                tools=plots.TOOLS, queries={key: v[1] for key, v in PROJECTS.items()})


def report(file, data):
    template = (BASE / "coding/indexing-v4.2.5.html.in").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    assert template.count("__TRIALS__") == 1
    file.write_text(template.replace("__TRIALS__", payload), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write a standalone HTML copy with the individual rounds")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use normal Python so validation runs")
    cold, restart, deep, agents, sessions = collect()
    data = sample_data(cold, restart, deep, agents, sessions)
    plots.render(deep, agents)
    if args.report:
        report(args.report, data)
    for metric in ("restored", "restart", "session", "subsequent",
                   "cold", "full", "index", "direct", "warm", "snapshot", "rss", "cpu", "buildRss", "buildCpu"):
        for base in VERSIONS[:-1]:
            deltas = [100 * (median(g["series"][VERSIONS[-1]][metric]) / median(g["series"][base][metric]) - 1)
                      for g in data["groups"] if metric in g["series"][base]]
            print(metric, base, sum(d < 0 for d in deltas), "/", len(deltas), f"{min(deltas):+.2f}% to {max(deltas):+.2f}%")


if __name__ == "__main__":
    main()
