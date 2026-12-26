"""Measure a fresh index and a second process using its unchanged snapshot."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from cold import PROJECTS, locations
from graph import INDEX, checkout, target_platform
import servers


def run(root, data, restart):
    _, query, required = PROJECTS[root.name]
    start = perf_counter()
    server = servers.Server("latent", root, code_only=False, data=data)
    try:
        version = server.info["serverInfo"]["version"]
        lookup = server.call("code_explore", mode="lookup", query=query)["structuredContent"]
        first = perf_counter()
        source = server.call("code_explore", mode="source", query=query)["structuredContent"]
        complete = perf_counter()
        if source.get("indexBuilding") or not source["symbols"] or (restart and lookup.get("indexBuilding")):
            raise ValueError(f"Incomplete graph for {root.name}")
        hits = locations(lookup)
        if required not in {file for file, *_ in hits}:
            raise ValueError(f"Missing definition for {query}")
        result = dict(firstMs=round((first-start)*1000, 2), graphResponseMs=round((complete-start)*1000, 2))
        server.proc.stdin.close()
        if sys.platform == "linux":
            # Use the child's own high-water mark, including snapshot serialization.
            _, status, usage = os.wait4(server.proc.pid, 0)
            server.proc.returncode = os.waitstatus_to_exitcode(status)
            result.update(peakKiB=usage.ru_maxrss, cpuMs=round((usage.ru_utime+usage.ru_stime)*1000))
        if server.proc.wait(timeout=45) != 0:
            raise RuntimeError(f"Server failed to shut down for {root.name}")
        log = (Path(data.name) / "server.log").read_text(encoding="utf-8")
        (files, symbols, parsed, index_ms), = INDEX.findall(log)
        if int(files) != source["indexedFiles"] or int(symbols) != source["indexedSymbols"]:
            raise ValueError(f"Index counts differ for {root.name}")
        if restart:
            if int(parsed) or "Code parser:" in log:
                raise ValueError("An unchanged restart should not parse files")
        elif not int(parsed):
            raise ValueError("Expected a complete initial build")
        elif version == "4.2.4" and ("Code parser: native" not in log or "Code parser: wasm" in log):
            raise ValueError("Expected the embedded native parser")
        result.update(parsed=int(parsed), indexMs=int(index_ms))
        return (version, int(files), int(symbols), hits), result
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned checkouts")
    parser.add_argument("--trials", default=6, type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("binaries", type=Path, nargs=2)
    args = parser.parse_args()
    roots = [(args.root / p).resolve() for p in PROJECTS]
    for root in roots:
        checkout(root, args.fetch)
    output = args.output.open("w", encoding="utf-8", newline="\n") if args.output else sys.stdout
    checks = {}
    for trial in range(args.trials):
        for i, root in enumerate(roots):
            order = args.binaries if (trial+i) % 2 == 0 else args.binaries[::-1]
            for position, binary in enumerate(order, 1):
                servers.BIN = binary.resolve()
                # Each pair shares one home, database and snapshot.
                data = tempfile.TemporaryDirectory()
                with data:
                    before, cold = run(root, data, False)
                    after, restart = run(root, data, True)
                if before != after or checks.setdefault(root.name, before[1:]) != before[1:]:
                    raise ValueError(f"Changed snapshot results for {root.name}")
                revision, query, _ = PROJECTS[root.name]
                print(json.dumps(dict(project=root.name, revision=revision, query=query,
                                      platform=target_platform(),
                                      version=before[0], indexedFiles=before[1], indexedSymbols=before[2],
                                      trial=trial+1, position=position, cold=cold, restart=restart)), file=output, flush=True)


if __name__ == "__main__":
    main()
