"""Measure launch to first answer and to a graph-dependent answer via MCP stdio."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import servers


PROJECTS = {
    # Checkout name, revision, exact symbol and required implementation file.
    "date-fns": ("a9739fb3e5384a810e90d7376446f6d84ecc5029", "minutesToHours", "pkgs/core/src/minutesToHours/index.ts"),
    "es-toolkit": ("bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a", "meanBy", "src/math/meanBy.ts"),
    "prettier": ("4ff5dc540fa09b25fb0c02709d227af5ca53cfbf", "formatWithCursor", "src/main/core.js"),
    "django": ("15883bc669303242742a81f06958175dddbb66de", "get_object_or_404", "django/shortcuts.py"),
}


def locations(result):
    return sorted((s["file"], s["name"], s["startLine"], s["endLine"]) for s in result["symbols"])


def run(binary, root, trial, position):
    sha, query, required = PROJECTS[root.name]
    servers.BIN = binary.resolve()
    start = perf_counter()
    server = servers.Server("latent", root, code_only=False)
    try:
        def ask(mode):
            return server.call("code_explore", mode=mode, query=query)["structuredContent"]

        cold = ask("lookup")
        first = perf_counter()
        # Source expands callees, so an exact-only partial index cannot satisfy it.
        graph = ask("source")
        complete = perf_counter()
        if graph.get("indexBuilding") or not graph["symbols"]:
            raise ValueError(f"Incomplete source result for {query}")
        hits = locations(cold)
        if required not in {file for file, *_ in hits}:
            raise ValueError(f"Missing {required} in {hits}")
        begin = perf_counter()
        warm = [ask("lookup") for _ in range(15)]
        elapsed = perf_counter() - begin
        if any(locations(result) != hits or result.get("indexBuilding") for result in warm):
            raise ValueError(f"Cold and warm locations differ for {query}")
        return dict(project=root.name, revision=sha, trial=trial, position=position,
                    version=server.info["serverInfo"]["version"], query=query,
                    firstMs=round((first-start)*1000, 2), graphResponseMs=round((complete-start)*1000, 2),
                    warmMeanMs=round(elapsed*1000/len(warm), 3), early=cold.get("indexBuilding", False),
                    indexedFiles=graph["indexedFiles"], indexedSymbols=graph["indexedSymbols"], hits=hits)
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("binaries", type=Path, nargs="+")
    parser.add_argument("--cycle", type=int, choices=[1, 2], default=1,
                        help="Use 2 to repeat the rotation with reversed binary order")
    args = parser.parse_args()
    roots = [(args.root / name).resolve() for name in PROJECTS]
    for root in roots:
        def git(*args):
            return subprocess.check_output(["git", "-C", root, *args], text=True).strip()
        if git("rev-parse", "HEAD") != PROJECTS[root.name][0] or git("status", "--porcelain"):
            raise ValueError(f"Expected clean pinned checkout at {root}")
    if args.cycle == 2:
        args.binaries.reverse()
    checks = {}
    for trial in range(len(args.binaries)):
        for i, root in enumerate(roots):
            offset = (trial + i) % len(args.binaries)
            for position, binary in enumerate(args.binaries[offset:] + args.binaries[:offset]):
                row = run(binary, root, trial+1+(args.cycle-1)*len(args.binaries), position+1)
                print(json.dumps(row), flush=True)
                # The pre-detection build can index fewer definitions.
                if row["version"] != "4.2.0":
                    signature = (row["indexedFiles"], row["indexedSymbols"], row["hits"])
                    if checks.setdefault(root.name, signature) != signature:
                        raise ValueError(f"Definition locations or graph counts differ for {root.name}")


if __name__ == "__main__":
    main()
