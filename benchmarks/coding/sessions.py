"""Time a saved restart through 72 calls spanning 32 different source files."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

from cold import PROJECTS, locations
from graph import DIGEST, INDEX, checkout, rotation, target_platform
from restart import run as seed
import servers


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def measure(root, data, queries, version):
    requests = [(mode, name, path) for i, (name, path) in enumerate(queries)
                for mode in (("lookup", "callers", "source") if i % 4 == 0 else ("lookup", "callers"))]
    results = []
    start = perf_counter()
    server = servers.Server("latent", root, code_only=False, data=data)
    try:
        for mode, name, _ in requests:
            results.append(server.call("code_explore", mode=mode, query=name))
            if len(results) == 1:
                first = perf_counter()
        end = perf_counter()
        if server.info["serverInfo"]["version"] != version:
            raise ValueError("Unexpected server version")
    finally:
        server.close()

    log = (Path(data.name) / "server.log").read_text(encoding="utf-8")
    if server.proc.returncode or "Code parser:" in log or [row[2] for row in INDEX.findall(log)] != ["0"]:
        raise ValueError(f"Expected a clean restart without parsing in {root.name}")
    evidence = []
    for (mode, name, path), result in zip(requests, results, strict=True):
        answer = result["structuredContent"]
        hits = locations(answer)
        if answer.get("indexBuilding") or path not in {hit[0] for hit in hits}:
            raise ValueError(f"Missing {path} in {mode} reply for {name}")
        # Ignore call order across independent builds, but retain each caller
        # and location. Source context may differ, so compare its locations.
        callers = sorted(result["content"][0]["text"].splitlines()) if mode == "callers" else []
        evidence.append((mode, name, hits, callers))
    return dict(requests=len(results), firstMs=round((first-start)*1000, 3),
                subsequentMs=round((end-first)*1000, 3), elapsedMs=round((end-start)*1000, 3),
                resultsSha256=signature(evidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--trials", default=12, type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("binaries", type=Path, nargs="+")
    args = parser.parse_args()
    platform = target_platform()
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for i, (repo, (revision, _, _)) in enumerate(PROJECTS.items()):
            root = (args.root / repo).resolve()
            checkout(root, args.fetch)
            with ExitStack() as stack:
                homes, versions, snapshots = {}, {}, {}
                graph = expected = None
                for binary in args.binaries:
                    data = tempfile.TemporaryDirectory()
                    stack.enter_context(data)
                    homes[binary] = data
                    servers.BIN = binary.resolve()
                    before, _, _ = seed(root, data, False)
                    versions[binary] = before[0]
                    snapshot, = (Path(data.name) / "code-index").glob("*.bin")
                    snapshots[snapshot] = sha256(snapshot.read_bytes()).digest()
                    info = json.loads(subprocess.check_output(["bun", DIGEST, snapshot, "--sample"], timeout=45))
                    if graph and info != graph:
                        raise ValueError(f"Different graphs or sample in {repo}")
                    graph = info
                queries = graph["queries"]
                for trial in range(args.trials):
                    for position, binary in enumerate(rotation(args.binaries, trial, i), 1):
                        servers.BIN = binary.resolve()
                        version = versions[binary]
                        row = measure(root, homes[binary], queries, version)
                        if expected and expected != row["resultsSha256"]:
                            raise ValueError(f"Different results in {repo} for {version}")
                        expected = row["resultsSha256"]
                        row.update(project=repo, revision=revision, version=version, platform=platform,
                                   trial=trial+1, position=position, graphSha256=graph["graphSha256"],
                                   queriesSha256=signature(queries))
                        if trial == 0 and position == 1:
                            row["queries"] = queries
                        print(json.dumps(row), file=out, flush=True)
                for path, digest in snapshots.items():
                    if sha256(path.read_bytes()).digest() != digest:
                        raise ValueError(f"Snapshot unexpectedly changed for {repo}")
                print(platform, repo, len(queries), "files, verified rounds", args.trials, flush=True)


if __name__ == "__main__":
    main()
