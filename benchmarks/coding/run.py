"""Two-file repair benchmark. Run from the repo root, on disposable checkouts only."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from servers import LAB, Server

# name, original expression, injected regression. No reference answer goes to the model.
DATE = "date-fns"
ES = "es-toolkit"
REVS = {
    DATE: "a9739fb3e5384a810e90d7376446f6d84ecc5029",
    ES: "bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a",
}
PORTS = {"lfm": 39877, "qwen": 39876, "coder": 39878}
METHODS = ["rg", "latent", "index", "ast"]
TASKS = [
    (
        DATE,
        "rounding",
        "Truncate incomplete units toward zero, including negative durations.",
        "return",
        [
            ("minutesToHours", "Math.trunc(hours)", "Math.floor(hours)"),
            ("secondsToMinutes", "Math.trunc(minutes)", "Math.ceil(minutes)"),
        ],
    ),
    (
        ES,
        "averages",
        "Fix arithmetic averages. Divide each sum by the count of elements.",
        "return",
        [
            ("mean", "sum(nums) / nums.length", "sum(nums) * nums.length"),
            (
                "meanBy",
                "sumBy(items, item => getValue(item)) / items.length",
                "sumBy(items, item => getValue(item)) / (items.length + 1)",
            ),
        ],
    ),
    (
        DATE,
        "ordering",
        "Compare dates strictly. Equal timestamps must be false in both directions.",
        "return",
        [
            (
                "isBefore",
                "+toDate(date) < +toDate(dateToCompare)",
                "+toDate(date) <= +toDate(dateToCompare)",
            ),
            (
                "isAfter",
                "+toDate(date) > +toDate(dateToCompare)",
                "+toDate(date) >= +toDate(dateToCompare)",
            ),
        ],
    ),
    (
        ES,
        "totals",
        "Remove the constant offset from both totals. Empty sums must be zero.",
        "let result =",
        [("sum", "0", "1"), ("sumBy", "0", "-1")],
    ),
]


def path(repo, name):
    return f"pkgs/core/src/{name}/index.ts" if repo == DATE else f"src/math/{name}.ts"


def find(tool, server, root, repo, names, literal):
    # All adapters use a single batched request, scoped to the production package.
    scope = "pkgs/core/src" if repo == DATE else "src/math"
    pattern = r"^export function (" + "|".join(names) + r")\b"
    if tool == "latent":
        return server.call(
            "code_explore",
            mode="edit",
            query=" ".join(names),
            scope=scope,
            contains=literal,
        )["content"][0]["text"]
    if tool == "rg":
        cmd = [
            "rg",
            "--no-config",
            "--heading",
            "--sort",
            "path",
            "-n",
            "-A",
            "6",
            "-g",
            "*.ts",
            pattern,
            scope,
        ]
        return subprocess.run(
            cmd, cwd=root, capture_output=True, text=True, check=False
        ).stdout.strip()
    if tool == "index":
        r = server.call(
            "search_code_advanced",
            pattern=pattern,
            regex=True,
            context_lines=6,
            file_pattern=scope + "/**/*.ts",
            max_results=100,
        )
        # Render the hits directly, without JSON field names or the pagination metadata.
        rows = json.loads(r["content"][0]["text"])["results"]
        out = []
        prev = None
        for row in rows:
            if row["file"] != prev:
                prev = row["file"]
                out.append(prev.removeprefix("./"))
            out.append(str(row["line"]) + " " + row["text"])
        return "\n".join(out)
    rule = {
        "id": "search",
        "language": "TypeScript",
        "rule": {
            "kind": "function_declaration",
            "has": {"field": "name", "regex": "^(" + "|".join(names) + ")$"},
        },
    }
    result = server.call(
        "find_code_by_rule", project_folder=str(root / scope), yaml=json.dumps(rule)
    )
    return result["content"][0]["text"].replace(str(root) + "/", "")


def infer(model, messages, grammar):
    payload = dict(
        model=model,
        messages=messages,
        temperature=0,
        seed=42,
        cache_prompt=len(messages) > 2,
        grammar=grammar,
        max_tokens=108,
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORTS[model]}/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        data = json.load(r)
    action = data["choices"][0]["message"]["content"].strip()
    messages.append(dict(role="assistant", content=action))
    return dict(action=action, usage=data["usage"])


def test(root, repo, changes, task):
    imports = "".join(
        f'import {{ {name} as {label} }} from "./{path(repo, name)}";\n'
        for (name, _, _), label in zip(changes, ["a", "b"])
    )
    script = (Path(__file__).parent / "checks.ts.txt").read_text()
    (root / "check.mts").write_text(
        imports + "const task=" + json.dumps(task) + ";\n" + script
    )
    p = subprocess.run(
        ["bun", "--no-install", "check.mts"], cwd=root, capture_output=True, timeout=10
    )
    return p.returncode == 0


def prepare(root, spec):
    repo, task, _, literal, changes = spec
    shutil.copytree(
        LAB / repo,
        root,
        ignore=shutil.ignore_patterns(".git", "node_modules", ".code-index"),
        symlinks=True,
    )
    assert test(root, repo, changes, task), "Upstream control failed"
    seeds = {}
    for name, good, bad in changes:
        file = root / path(repo, name)
        src = file.read_text()
        original = f"  {literal} {good};"
        assert src.count(original) == 1, (file, original)
        seed = src.replace(original, f"  {literal} {bad};")
        file.write_text(seed)
        seeds[name] = (file, seed, bad)
    assert not test(root, repo, changes, task), "Regression escaped checks"
    (root / "check.mts").unlink()
    return seeds


def apply(answer, seeds, literal):
    edits = {}
    for line in answer.splitlines():
        name, _, expr = line.partition(":")
        expr = expr.strip().removeprefix(literal + " ").strip().rstrip(";,").rstrip()
        if name not in seeds or name in edits or not expr:
            return False
        file, source, bad = seeds[name]
        # Only arithmetic expressions in known functions. Never execute arbitrary model scripts.
        allowed = set(re.findall(r"[A-Za-z_]\w*", bad)) | {
            "Math",
            "trunc",
            "floor",
            "ceil",
            "round",
        }
        # Permit equivalent arithmetic using the function parameter or
        # conversion constant from a local assignment, even when the changed
        # line refers only to the derived variable.
        for rhs in re.findall(r"^  const [A-Za-z_]\w* = ([\w /]+);$", source, re.M):
            allowed.update(re.findall(r"[A-Za-z_]\w*", rhs))
        if (
            not re.fullmatch(r"[a-zA-Z0-9_ +*/.,()=<>-]+", expr)
            or set(re.findall(r"[A-Za-z_]\w*", expr)) - allowed
        ):
            return False
        edits[name] = source.replace(f"  {literal} {bad};", f"  {literal} {expr};")
    if set(edits) != set(seeds):
        return False
    for name, src in edits.items():
        seeds[name][0].write_text(src)
    return True


def run(model, tool, spec, root, seeds):
    repo, task, issue, literal, changes = spec
    names = [v[0] for v in changes]
    for f, seed, _ in seeds.values():
        f.write_text(seed)
    messages = [
        dict(
            role="system",
            content="Repair TypeScript code. Inspect with SEARCH, then fix both functions. Search one or both symbols per turn. Prefer batching.",
        ),
        dict(
            role="user",
            content=f"{names[0]} and {names[1]}: {issue} Fix the {literal} lines.",
        ),
    ]
    t = time.monotonic()
    server = None if tool == "rg" else Server(tool, root)
    try:
        boot = time.monotonic() - t
        choices = names + [" ".join(names), " ".join(reversed(names))]
        search = (
            'root ::= "SEARCH " (' + " | ".join(json.dumps(s) for s in choices) + ")"
        )
        turns = [infer(model, messages, search)]
        query = turns[0]["action"].split()[1:]
        t0 = time.monotonic()
        result = find(tool, server, root, repo, query, literal)
        lookup = time.monotonic() - t0
        if len(query) == 1:
            other = next(n for n in names if n not in query)
            messages.append(
                dict(role="user", content=result + "\nInspect the other function.")
            )
            turns.append(infer(model, messages, 'root ::= "SEARCH ' + other + '"'))
            query.append(other)
            t0 = time.monotonic()
            extra = find(tool, server, root, repo, [other], literal)
            lookup += time.monotonic() - t0
            combined = result + "\n" + extra
            result = extra
        else:
            combined = result
        for n, (_, _, bad) in seeds.items():
            assert (
                path(repo, n) in combined and literal + " " + bad + ";" in combined
            ), (tool, combined)
        messages.append(
            dict(
                role="user",
                content=result
                + f"\nWrite only replacement expressions after '{literal}'. Preserve local variable names. One line for {names[0]} and one for {names[1]}.",
            )
        )
        success = False
        for _ in range(2):
            grammar = (
                'root ::= "'
                + names[0]
                + ': " expr "\\n'
                + names[1]
                + ': " expr\n'
                + "expr ::= [a-zA-Z0-9_ +*/.,()=<>-]{1,72}"
            )
            turns.append(infer(model, messages, grammar))
            if (
                set(query) == set(names)
                and result
                and apply(turns[-1]["action"], seeds, literal)
                and test(root, repo, changes, task)
            ):
                success = True
                break
            messages.append(
                dict(
                    role="user",
                    content="Patch rejected or tests failed. Retry both expressions only, preserving variable names.\n"
                    + issue,
                )
            )
        ms = round((time.monotonic() - t) * 1000)
        usage = [v["usage"] for v in turns]
        print(
            json.dumps(
                dict(
                    model=model,
                    tool=tool,
                    project=repo,
                    task=task,
                    passed=success,
                    ms=ms,
                    startupMs=round(1000 * boot),
                    lookupMs=round(1000 * lookup),
                    chars=len(combined),
                    evidenceSha256=hashlib.sha256(combined.encode()).hexdigest(),
                    input=sum(v["prompt_tokens"] for v in usage),
                    output=sum(v["completion_tokens"] for v in usage),
                    total=sum(v["total_tokens"] for v in usage),
                    turns=turns,
                )
            ),
            flush=True,
        )
    finally:
        if server:
            server.close()
        (root / "check.mts").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=PORTS)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    for repo, sha in REVS.items():
        assert (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=LAB / repo, text=True
            ).strip()
            == sha
        )
    for i, spec in enumerate(TASKS):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / spec[0]
            seeds = prepare(root, spec)
            if args.validate:
                repo, task, _, literal, changes = spec
                for tool in METHODS:
                    s = None if tool == "rg" else Server(tool, root)
                    try:
                        data = find(tool, s, root, repo, list(seeds), literal)
                        print(task, tool, len(data), data[:115], flush=True)
                        for name, (_, _, bad) in seeds.items():
                            assert (
                                path(repo, name) in data and f"{literal} {bad};" in data
                            ), (tool, data)
                    finally:
                        if s:
                            s.close()
                continue
            for j, model in enumerate(PORTS):
                if args.model and model != args.model:
                    continue
                k = (i + 2 * j) % len(METHODS)
                for tool in METHODS[k:] + METHODS[:k]:
                    run(model, tool, spec, root, seeds)


if __name__ == "__main__":
    main()
