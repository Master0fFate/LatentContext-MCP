# LatentContext v4 benchmarks

On the standard 512-note workload, mean retrieval fell from **2,625 ms to 69 ms**. In v3, recording each selected note rewrote the whole database. v4 records all selected notes in one SQLite transaction with WAL and full synchronization.

## Results

Warm in-process measurements on Linux x64, AMD EPYC 9V74, four CPUs available, Node.js 24.22.3. Each row compares the same workload in separate v3.0.0 (`e42a13c`) and v4 processes on the same machine. Retrieval times include access logging. Both versions used the same tokenizer and model runtime. Timing preceded the final audit-only dependency updates. They exclude setup, model downloads, MCP transport and cold startup.

| Workload | Runs | v3 mean (ms) | v4 mean (ms) | Mean speedup | v3 p95 (ms) | v4 p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 mixed notes | 15 | 2,624.85 | 68.71 | 38.2× | 4,604.47 | 92.64 |
| 10,000 overlapping summaries | 5 | 11,172.041 | 102.724 | 108.8× | 12,224.761 | 173.456 |
| 100,000 summaries, 100 eligible | 10 | 2,228.263 | 4.231 | 526.7× | 2,684.475 | 8.205 |
| Store one summary at 100,000 rows | 30 | 60.661 | 0.540 | 112.3× | 118.335 | 0.981 |
| Top 20 of 10,000 precomputed vectors | 20 | 13.938 | 11.727 | 1.19× | 18.701 | 15.102 |
| Store a summary with MiniLM | 32 | 74.348 | 57.079 | 1.30× | 230.222 | 206.293 |
| Lexical retrieval, model loaded | 100 | 25.614 | 6.225 | 4.11× | 48.012 | 18.593 |
| Hybrid retrieval with MiniLM | 100 | — | 21.489 | — | — | 60.028 |

**Hybrid is optional.** On the same 33 notes it cost about 15 ms extra per query compared with v4 lexical ranking. The paraphrase check passed. A single example cannot establish overall search quality. The model write comparison uses the lexical-mode processes. The separate v4 hybrid process averaged 46.446 ms per write, illustrating the variability of inference timings.

These are single-machine measurements. With fewer than 20 samples, nearest-rank p95 is the slowest sample. Storage speed, CPU scheduling and the number of selected notes affect timings. The 100k read is deliberately selective. It measures the indexed confidence filter and does not predict an unfiltered 100k scan.

## What runs

- **Retrieval** stores 384 events and 128 summaries across eight topics. Queries rotate topics with an 8,000-token budget. Set `LATENTCONTEXT_BENCH_ENTRIES` and `LATENTCONTEXT_BENCH_RUNS` to change the defaults.
- **Scale** bulk-loads Tier 1 rows in transactions outside the timer. Every note shares two terms with all the others. The first read considers all 10k notes. The second keeps one in 1,000 via `minConfidence`. Both have a 128-token budget. Writes use the public storage function with embeddings disabled. The vector test uses synthetic 384-dimensional inputs and a warmed cache.
- **Model** uses local FP32 Xenova/all-MiniLM-L6-v2 weights, checks for a nonzero embedding, and stores 33 summaries including a warmup. Lexical retrieval and hybrid retrieval both use a 64-token budget. The hybrid check requires “car maintenance” to retrieve an automobile repair note. Set `LATENTCONTEXT_BENCH_MODEL` to a local model directory for offline runs.
- **Regression tests** compare rare-term probes against a linear reference across six thresholds. A 10k-note fixture checks that the implementation makes zero full pair comparisons when a unique term rules out duplicates. Heavily overlapping near-duplicates can still require quadratic work.

## Reproduce

From the v4 checkout, run each command separately. The model benchmark downloads weights on first use unless a local directory is supplied.

```bash
export ONNXRUNTIME_NODE_INSTALL_CUDA=skip
npm ci
npm run benchmark:retrieval
npm run benchmark:scale
npm run benchmark:model
npm run benchmark:model -- --hybrid
```

For the baseline, copy the same timing harnesses into a temporary worktree. Run them with Node and tsx directly. v3 does not have a hybrid mode.

```bash
git worktree add --detach ../latent-v3 v3.0.0
cp benchmarks/*.ts ../latent-v3/benchmarks/
cd ../latent-v3
npm ci
node --import tsx benchmarks/retrieval.bench.ts
node --import tsx benchmarks/scale.bench.ts
node --import tsx benchmarks/model.bench.ts
```
