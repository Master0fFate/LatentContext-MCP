"""Cold symbol indexing through a verified function body on two stdio MCP servers."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

from cold import PROJECTS
from graph import checkout
import servers

# Inclusive line ranges in the pinned revisions. Verify the actual body before
# accepting a result. The servers have different file filters and output formats.
RANGES = {"date-fns": (25, 28), "es-toolkit": (18, 20), "prettier": (314, 356), "django": (69, 94)}
PEER = "543f028442d98109f8835c42e22b13f870b71be7"


def trial(tool, root):
    revision, name, file = PROJECTS[root.name]
    first, last = RANGES[root.name]
    lines = (root / file).read_text(encoding="utf-8").splitlines()[first - 1:last]
    expected = "\n".join(lines)
    numbered = "\n".join(f"{i}\t{line}" for i, line in enumerate(lines, first))
    start = perf_counter()
    server = servers.Server(tool, root, code_only=False, isolate_temp=True)
    try:
        if tool == "index":
            message = server.call("build_deep_index")["content"][0]["text"]
            count = re.fullmatch(r"Project re-indexed\. Found (\d+) files\.", message)
            if not count:
                raise ValueError(message[:500])

        def request():
            if tool == "index":
                return server.call("get_symbol_body", file_path=file, symbol_name=name)
            return server.call("code_explore", mode="source", query=name, token_budget=8000)

        answer = request()
        complete = perf_counter()
        begin = perf_counter()
        warm = [request() for _ in range(5)]
        warm_ms = (perf_counter() - begin) * 1000 / len(warm)
        for response in [answer, *warm]:
            text = response["content"][0]["text"]
            if tool == "index":
                data = json.loads(text)
                good = (data.get("status") == "success" and not data.get("truncated")
                        and (data["file_path"], data["line"], data["end_line"]) == (file, first, last)
                        and data["code"].rstrip("\r\n") == expected)
                files = int(count[1])
            else:
                data = response["structuredContent"]
                body = text.partition("## " + file + "\n")[2].partition("\n\n## ")[0]
                good = not data.get("indexBuilding") and numbered in body
                files = data["indexedFiles"]
            if not good:
                raise ValueError(f"{tool} did not return the complete {file}:{first}-{last}")
        return dict(tool="Code Index MCP" if tool == "index" else "Latent Context",
                    version=server.info["serverInfo"]["version"], project=root.name, revision=revision,
                    query=name, file=file, startLine=first, endLine=last, indexedFiles=files,
                    bodySha256=hashlib.sha256(expected.encode()).hexdigest(),
                    coldMs=round((complete-start)*1000, 2), warmMeanMs=round(warm_ms, 3))
    finally:
        server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--trials", default=6, type=int)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing pinned checkouts")
    args = parser.parse_args()
    peer = servers.LAB / "code-index-mcp"
    revision = subprocess.check_output(["git", "-C", peer, "rev-parse", "HEAD"], text=True).strip()
    if revision != PEER or subprocess.check_output(["git", "-C", peer, "status", "--porcelain"]):
        raise ValueError(f"Expected clean Code Index MCP checkout at {PEER}")
    roots = [(args.root / p).resolve() for p in PROJECTS]
    for root in roots:
        checkout(root, args.fetch)
    for i in range(args.trials):
        for j, root in enumerate(roots):
            order = ["latent", "index"]
            if (i+j) % 2:
                order.reverse()
            for pos, tool in enumerate(order):
                row = trial(tool, root)
                row.update(trial=i+1, position=pos+1)
                if tool == "index":
                    row["toolRevision"] = PEER
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
