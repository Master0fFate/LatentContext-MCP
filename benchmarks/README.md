# LatentContext 4.1 benchmarks

For repeated symbol navigation on 4,096 generated files, the standalone server answered in **1.96 ms** with **19 text tokens**. A fresh ripgrep process took **34.06 ms** and returned **65 tokens**. Including ten lines on either side brought ripgrep to **267 tokens**. This gives a 94.3% latency reduction against bare ripgrep and text savings of 70.8% against bare results or 92.9% against contextual results.

The first lookup on a new index cost **2.88 seconds**. At the observed rates it takes roughly 90 sequential lookups to recover that cost against bare ripgrep if indexing has no overlap with other work. For a one-off literal search, use ripgrep. For repeated exploration, keep the server running and request `mode: "callers"` to get file and line locations. Switch to `source` before editing.

![Three linear plots of mean warm latency, text tokens and first response time by file count](navigation.svg)

## Find a definition and its direct callers

Each cell shows mean milliseconds per warm query and mean output text tokens. The first row uses the actual [v4.0.0 source](https://github.com/Master0fFate/LatentContext-MCP/tree/v4.0.0/src). Other rows use generated TypeScript files. The chart keeps the two corpora separate.

| Files | Bare rg | rg ±10 lines | 4.0 default | 4.1 source | 4.1 callers |
|---:|---:|---:|---:|---:|---:|
| 24 real | 12.97 / 70 | 12.91 / 1,080 | 4.08 / 510 | 2.97 / 192 | 3.20 / 26 |
| 64 | 13.85 / 65 | 11.57 / 267 | 2.76 / 227 | 8.71 / 143 | 6.78 / 19 |
| 256 | 18.16 / 65 | 11.30 / 267 | 3.73 / 518 | 3.28 / 143 | 5.74 / 19 |
| 1,024 | 19.42 / 65 | 17.43 / 267 | 6.92 / 1,105 | 2.01 / 145 | 3.14 / 19 |
| 2,048 | 23.01 / 65 | 31.00 / 267 | 6.15 / 1,127 | 1.92 / 145 | 1.72 / 19 |
| 4,096 | 34.06 / 65 | 32.72 / 267 | 11.00 / 1,197 | 1.53 / 145 | 1.96 / 19 |

**What changed from 4.0?** For the closest comparison, use the two source modes. At 4,096 files, exact matching cut mean latency by 86.1% and text by 87.9%. The old search included extra fuzzy matches among similar identifiers. The compact callers mode omits source bodies, cutting latency by 82.2% and text by 98.4% against 4.0. The smaller 64- and 256-file caller workloads ran slower than 4.0. Cold first response on 4,096 files grew from 2.27 s to 2.88 s.

**What reaches the model?** This depends on the host. At 4,096 files the entire serialized SDK tool result averaged **90.7 tokens** for callers, 234.7 for source and 1,664.9 for 4.0. A host forwarding the whole object uses more tokens for callers than the raw 65-token ripgrep output. Text-only hosts see 19. Counts use cl100k_base and exclude request arguments, tool schemas, model reasoning and transport envelopes. They measure output size, not the cost of an entire agent session.

### Procedure

- Linux x64, four available CPUs, Node 24.22.3 for v4.0.0, Bun 1.5.0 for v4.1.0, ripgrep 15.2.0. Same machine, three trials, one initial query then 25 timed queries per method and corpus in each trial. Means give all 75 warm queries equal weight. [Per-trial means, p95 and first calls](agent-results.jsonl) include run-to-run variation.
- The [harness](agents.bench.ts) invokes `rg --no-config --no-heading -n -w -C 0 SYMBOL .` or `-C 10` in a new process per query. MCP uses a persistent SDK client over stdio with a fresh data directory per trial, corpus and version. First response includes launch, handshake and indexing. 4.1 source follows callers on the same server and has no separate cold result. The filesystem cache is not flushed. Runs use fixed method order and shared cloud hardware, so small differences can be noise.
- Generated files form definition/checkout pairs with similar symbol names and one direct caller per function. Each trial queries 25 distinct identifiers among the first 32 pairs. The real tree uses five hand-checked queries repeated five times. Each method must include the expected definition and invocation lines. The harness also checks MCP errors and indexed file counts. Additional results are allowed. Name-based matches can be ambiguous, particularly for dynamic dispatch and aliases.
- These are scripted client tasks. They check whether tools answer the request. They do not measure autonomous model tool choice, edit quality or total task completion time.

## Memory and embeddings

Mean milliseconds, including retrieval access logging. The session test uses 384 events, 128 summaries and an 8,000-token budget, with 15 measured queries per trial over three trials. Other rows use one warmed process per version. MiniLM uses the same local FP32 weights. [Memory measurements and p95](memory-results.jsonl) · [Earlier v3 to v4 comparison](https://github.com/Master0fFate/LatentContext-MCP/blob/v4.0.0/benchmarks/README.md)

| Operation | Runs per version | 4.0 | 4.1 |
|---|---:|---:|---:|
| Retrieve from 512 notes | 45 | 92.47 | 15.19 |
| Rank all 10,000 summaries | 5 | 77.34 | 159.14 |
| Filter 100,000 summaries to 100 | 10 | 3.19 | 1.76 |
| Store summary among 100,000 | 30 | 0.57 | 0.54 |
| Search 10,000 precomputed vectors | 20 | 9.03 | 8.91 |
| Store with MiniLM | 32 | 21.28 | 43.50 |
| Retrieve with MiniLM hybrid ranking | 100 | 40.67 | 8.85 |

Session retrieval improved by 83.6%. Dense ranking and embedding-backed writes took about twice as long in these runs. The dense test has only five samples and a high p95. Measure on your own workload before relying on any speedup.

## Reproduce

From the repository root with Bun, Node for the older version, Git and ripgrep installed, use a separate worktree for 4.0. Set the model directory to a local copy of Xenova/all-MiniLM-L6-v2 with tokenizer files and `onnx/model.onnx` for the optional model test.

```sh
bun install --frozen-lockfile --ignore-scripts
bun run build
git worktree add --detach ../lc40 v4.0.0
(cd ../lc40 && bun install --ignore-scripts && bun run build)
export LC_V4_ENTRY="$(cd ../lc40 && pwd)/dist/index.js"
for trial in 1 2 3; do
  bun benchmarks/agents.bench.ts > "trial-$trial.jsonl"
  (cd ../lc40 && node --import tsx benchmarks/retrieval.bench.ts)
  bun benchmarks/retrieval.bench.ts
done
(cd ../lc40 && node --import tsx benchmarks/scale.bench.ts)
bun benchmarks/scale.bench.ts
export LATENTCONTEXT_BENCH_MODEL=/absolute/path/to/miniLM
(cd ../lc40 && node --import tsx benchmarks/model.bench.ts --hybrid)
bun benchmarks/model.bench.ts --hybrid
```

To regenerate the figure from the published results, run `bun benchmarks/chart.ts`. To plot your own trials, concatenate the three trial files into `benchmarks/agent-results.jsonl` first.
