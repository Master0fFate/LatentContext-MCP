#!/usr/bin/env bash
# Run from the current project with the three adjacent checkouts already built.
set -euo pipefail
export LC_V4_ENTRY="$(cd ../lc40 && pwd)/dist/index.js"
export LC_PREVIOUS="$(cd ../lc41 && pwd)/dist/latentcontext"
: "${LATENTCONTEXT_BENCH_MODEL:?set to an absolute directory containing FP32 MiniLM}"
out="${1:-dist}"
mkdir -p "$out"
current=$(bun -e 'console.log(require("./package.json").version)')
versions=(4.0.0 4.1.0 "$current")
for trial in 1 2 3; do
    LC_OFFSET=$((trial-1)) bun benchmarks/agents.bench.ts | jq -c --argjson trial "$trial" '. + {trial:$trial}' > "$out/nav-$trial.jsonl"
    for i in 0 1 2; do
        v=${versions[(trial+i-1)%3]}
        (
            run=(bun)
            case "$v" in
                4.0.0) cd ../lc40; run=(node --import tsx);;
                4.1.0) cd ../lc41;;
            esac
            "${run[@]}" benchmarks/scale.bench.ts
            "${run[@]}" benchmarks/model.bench.ts --hybrid
            "${run[@]}" benchmarks/retrieval.bench.ts
        ) | jq -c --argjson trial "$trial" --arg version "$v" '. + {trial:$trial,version:$version}' > "$out/mem-$trial-$v.jsonl"
    done
done
cat "$out"/nav-{1,2,3}.jsonl > "$out/navigation-results.jsonl"
cat "$out"/mem-{1,2,3}-{4.0.0,4.1.0,"$current"}.jsonl > "$out/memory-results.jsonl"
