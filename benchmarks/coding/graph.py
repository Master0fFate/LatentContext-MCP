"""Time real MCP answers, verify the complete graph, and rotate binary order."""

import argparse
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter

from cold import PROJECTS, locations
import servers

REPOS = {
    "date-fns": "date-fns/date-fns",
    "es-toolkit": "toss/es-toolkit",
    "prettier": "prettier/prettier",
    "django": "django/django",
}
INDEX = re.compile(r"Code index .+: (\d+) files, (\d+) symbols, (\d+) parsed, 0 removed in (\d+)ms")
DIGEST = Path(__file__).with_name("digest.ts").resolve()


def checkout(root, fetch):
    pin = PROJECTS[root.name][0]

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "-C", root, *args],
            text=True, encoding="utf-8").strip()

    if fetch and not root.exists():
        root.mkdir(parents=True)
        git("init", "--quiet")
        git("fetch", "--quiet", "--depth=1", "https://github.com/" + REPOS[root.name] + ".git", pin)
        git("checkout", "--quiet", "--detach", pin)
    if git("rev-parse", "HEAD") != pin or git("status", "--porcelain"):
        raise ValueError(f"Expected clean pinned checkout at {root}")
    return len(git("ls-files", "-z").split("\0")) - 1


def measure(binary, root, direct, require_native):
    revision, query, required = PROJECTS[root.name]
    servers.BIN = binary.resolve()
    start = perf_counter()
    server = servers.Server("latent", root, code_only=False)
    try:
        version = server.info["serverInfo"]["version"]

        def ask(mode):
            return server.call("code_explore", mode=mode, query=query)["structuredContent"]

        if not direct:
            cold = ask("lookup")
            first = perf_counter()
        graph = ask("source")
        complete = perf_counter()
        if graph.get("indexBuilding") or not graph["symbols"]:
            raise ValueError(f"Incomplete source response from {version} for {query}")
        begin = perf_counter()
        warm = [ask("lookup") for _ in range(15)]
        elapsed = perf_counter() - begin
        hits = locations(warm[0] if direct else cold)
        if required not in {file for file, *_ in hits} or any(locations(r) != hits for r in warm):
            raise ValueError(f"Missing or changing definition in {version} for {query}: {hits}")

        # All shutdown and graph verification work is outside the timings.
        server.proc.stdin.close()
        if server.proc.wait(timeout=45) != 0:
            raise RuntimeError(f"Failed to shut down {version}")
        data = Path(server.data.name)
        log = (data / "server.log").read_text(encoding="utf-8")
        measurements = INDEX.findall(log)
        if len(measurements) != 1:
            raise ValueError(f"Expected one full index from {version}: {log[-1500:]}")
        files, symbols, parsed, index_ms = map(int, measurements[0])
        if version in ("4.2.4", "4.2.5") and require_native and ("Code parser: native" not in log or "Code parser: wasm" in log):
            raise RuntimeError("The benchmark requires the embedded native parser")
        snapshot, = (data / "code-index").glob("*.bin")
        digest = json.loads(subprocess.check_output(["bun", DIGEST, snapshot], timeout=45))
        if (files != graph["indexedFiles"] or files != digest["files"] or
                symbols != graph["indexedSymbols"] or symbols != digest["definitions"] or
                parsed != files + digest["skipped"]):
            raise ValueError(f"Inconsistent cold graph from {version}: {digest}")
        row = dict(project=root.name, revision=revision, query=query, version=version,
                   scenario="source" if direct else "lookup-source", graphResponseMs=round((complete-start)*1000, 2),
                   indexMs=index_ms, warmMeanMs=round(elapsed*1000/len(warm), 3),
                   indexedFiles=files, indexedSymbols=symbols, parsed=parsed,
                   references=digest["references"], graphSha256=digest["graphSha256"], hits=hits)
        if not direct:
            row.update(firstMs=round((first-start)*1000, 2), early=cold.get("indexBuilding", False))
        return row
    finally:
        server.close()


def target_platform():
    system = {"Windows": "windows", "Darwin": "macos", "Linux": "linux"}[platform.system()]
    return system + ("-arm64" if platform.machine().lower() in ("arm64", "aarch64") else "-x64")


def rotation(binaries, trial, project):
    # Three binaries occupy each position once over three trials. Reverse
    # the order for the next cycle to cover all six permutations.
    count = len(binaries)
    order = binaries if count <= 2 or trial // count % 2 == 0 else binaries[::-1]
    start = (trial + project) % count
    return order[start:] + order[:start]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned checkouts")
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--direct-trials", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--project", choices=REPOS, action="append")
    parser.add_argument("binaries", type=Path, nargs="+")
    args = parser.parse_args()
    roots = [(args.root / p).resolve() for p in (args.project or PROJECTS)]
    tracked = {p.name: checkout(p, args.fetch) for p in roots}
    target = target_platform()
    output = args.output.open("w", encoding="utf-8", newline="\n") if args.output else sys.stdout
    checks = {}
    for direct, trials in [(False, args.trials), (True, args.direct_trials)]:
        for i in range(trials):
            for j, root in enumerate(roots):
                for pos, binary in enumerate(rotation(args.binaries, i, j)):
                    row = measure(binary, root, direct, args.require_native)
                    row.update(platform=target, trial=i+1, position=pos+1, trackedFiles=tracked[root.name])
                    print(json.dumps(row), file=output, flush=True)
                    signature = (row["graphSha256"], row["hits"])
                    if checks.setdefault(root.name, signature) != signature:
                        raise ValueError(f"Different graph or lookup results on {target} in {root.name}")
                    if args.output:
                        print(target, root.name, row["scenario"], row["trial"], row["version"],
                              row["graphResponseMs"], "ms", flush=True)


if __name__ == "__main__":
    main()
