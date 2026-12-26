"""Small stdio MCP client. All benchmark repositories are disposable local copies."""

import json
import os
from pathlib import Path
import subprocess
import tempfile

LAB = Path(os.environ.get("LC_LAB", "../bench42")).resolve()
BIN = Path(os.environ.get("LC_BINARY", "dist/latentcontext")).resolve()


class Server:
    def __init__(self, tool, root, code_only=True, isolate_temp=False, data=None):
        self.owns_data = data is None
        self.data = data if data is not None else tempfile.TemporaryDirectory()
        temp = self.data.name
        env = dict(
            os.environ,
            HOME=temp,
            USERPROFILE=temp,
            LATENTCONTEXT_HIDE_CONSOLE="0",
            LATENTCONTEXT_CODE_ROOT=str(root),
            LATENTCONTEXT_DATA_DIR=temp,
            LATENTCONTEXT_CODE_ONLY=str(int(code_only)),
            PATH=str(LAB / "bin") + os.pathsep + os.environ["PATH"],
        )
        if isolate_temp:
            env.update(TMPDIR=temp, TEMP=temp, TMP=temp)
        cmd = {
            "latent": [BIN],
            "index": [LAB / "env/bin/code-index-mcp", "--project-path", root],
            "ast": [LAB / "ast/.venv/bin/python", LAB / "ast/main.py"],
        }[tool]
        self.proc = subprocess.Popen(
            cmd,
            cwd=root,
            env=env,
            text=True,
            encoding="utf-8",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self.n = 0
        self.info = self.request(
            "initialize",
            dict(
                protocolVersion="2025-06-18",
                capabilities={},
                clientInfo=dict(name="coding-bench", version="1"),
            ),
        )
        self.request("notifications/initialized", {}, notify=True)

    def request(self, method, params, notify=False):
        self.n += 1
        data = dict(jsonrpc="2.0", method=method, params=params)
        if not notify:
            data["id"] = self.n
        self.proc.stdin.write(json.dumps(data) + "\n")
        self.proc.stdin.flush()
        while not notify:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Unexpected server exit")
            response = json.loads(line)
            if response.get("id") == self.n:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response["result"]

    def call(self, name, **args):
        r = self.request("tools/call", dict(name=name, arguments=args))
        if r.get("isError"):
            raise ValueError(r["content"])
        return r

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=8)
        if self.owns_data:
            self.data.cleanup()
