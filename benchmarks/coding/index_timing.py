"""Time first and repeated MCP lookups against the pinned coding checkouts."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import servers


def run(binary, project, query, trial):
    servers.BIN = binary.resolve()
    start = perf_counter()
    server = servers.Server("latent", servers.LAB / project, code_only=False)
    try:
        for phase, count in (("cold", 1), ("warm", 15)):
            for _ in range(count):
                response = server.call("code_explore", mode="lookup", query=query)
                info = response["structuredContent"]
                assert info["symbols"]
            elapsed = (perf_counter() - start) * 1000 / count
            print(json.dumps(dict(project=project, trial=trial, phase=phase,
                                  version=server.info["serverInfo"]["version"],
                                  meanMs=round(elapsed, 2), files=info["indexedFiles"],
                                  symbols=info["indexedSymbols"])), flush=True)
            start = perf_counter()
    finally:
        server.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binaries", type=Path, nargs=2)
    args = parser.parse_args()
    for trial in range(4):
        for project, query in (("date-fns", "minutesToHours"), ("es-toolkit", "meanBy")):
            for binary in args.binaries[::1 if trial % 2 == 0 else -1]:
                run(binary, project, query, trial)
