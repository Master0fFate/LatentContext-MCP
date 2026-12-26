"""Measure a fresh index and a second process using its unchanged snapshot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from cold import PROJECTS, locations
from graph import INDEX, checkout, rotation, target_platform
import servers


def run(root, data, restart):
    _, query, required = PROJECTS[root.name]
    start = perf_counter()
    server = servers.Server("latent", root, code_only=False, data=data)
    try:
        initialized = perf_counter()
        version = server.info["serverInfo"]["version"]
        lookup = server.call("code_explore", mode="lookup", query=query)["structuredContent"]
        first = perf_counter()
        answer = server.call("code_explore", mode="source", query=query)
        complete = perf_counter()
        source = answer["structuredContent"]
        if source.get("indexBuilding") or not source["symbols"] or (restart and lookup.get("indexBuilding")):
            raise ValueError(f"Incomplete graph for {root.name}")
        hits = locations(lookup)
        if required not in {file for file, *_ in hits}:
            raise ValueError(f"Missing definition for {query}")
        # Check exact source and callers within the pair, after both timers.
        # File completion order can legitimately vary between independent builds.
        callers = server.call("code_explore", mode="callers", query=query)
        evidence = json.dumps([answer["content"], callers["content"]], sort_keys=True)
        result = dict(initMs=round((initialized-start)*1000, 2), firstMs=round((first-start)*1000, 2),
                      graphResponseMs=round((complete-start)*1000, 2),
                      answersSha256=hashlib.sha256(evidence.encode()).hexdigest())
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
        elif version in ("4.2.4", "4.2.5") and ("Code parser: native" not in log or "Code parser: wasm" in log):
            raise ValueError("Expected the embedded native parser")
        snapshot, = (Path(data.name) / "code-index").glob("*.bin")
        stat = snapshot.stat()
        result.update(parsed=int(parsed), indexMs=int(index_ms), snapshotBytes=stat.st_size)
        return (version, int(files), int(symbols), hits), result, stat.st_mtime_ns
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned checkouts")
    parser.add_argument("--trials", default=6, type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("binaries", type=Path, nargs="+")
    args = parser.parse_args()
    roots = [(args.root / p).resolve() for p in PROJECTS]
    for root in roots:
        checkout(root, args.fetch)
    output = args.output.open("w", encoding="utf-8", newline="\n") if args.output else sys.stdout
    checks = {}
    for trial in range(args.trials):
        for i, root in enumerate(roots):
            for position, binary in enumerate(rotation(args.binaries, trial, i), 1):
                servers.BIN = binary.resolve()
                # Each pair shares one home, database and snapshot.
                data = tempfile.TemporaryDirectory()
                with data:
                    before, cold, written = run(root, data, False)
                    after, restart, reopened = run(root, data, True)
                if written != reopened or cold["snapshotBytes"] != restart["snapshotBytes"]:
                    raise ValueError(f"Unchanged snapshot rewritten for {root.name}")
                if cold["answersSha256"] != restart["answersSha256"]:
                    raise ValueError(f"Source or caller output changed on restart for {root.name}")
                if before != after or checks.setdefault(root.name, before[1:]) != before[1:]:
                    raise ValueError(f"Changed snapshot results for {root.name}")
                if args.output:
                    print(target_platform(), root.name, trial+1, before[0], restart["firstMs"], "ms", flush=True)
                revision, query, _ = PROJECTS[root.name]
                print(json.dumps(dict(project=root.name, revision=revision, query=query,
                                      platform=target_platform(),
                                      version=before[0], indexedFiles=before[1], indexedSymbols=before[2],
                                      trial=trial+1, position=position, cold=cold, restart=restart)), file=output, flush=True)


if __name__ == "__main__":
    main()
