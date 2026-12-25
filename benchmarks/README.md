# LatentContext 4.1.1 measurements

## Real agent tasks

Across 12 attempts per tool, LatentContext used **450 fewer tokens (11.6%)** and **34.29 fewer seconds (20.2%)**. It returned the exact set of locations on 10 attempts. The ripgrep agent did so on five.

![Agent token costs and wall time by symbol, comparing LatentContext with ripgrep](tasks.svg)

| Backend | Input | Of which cached | Output | Total | Elapsed | Median per attempt | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| ripgrep | 3,558 | 1,112 | 328 | 3,886 | 169.97 s | 12.64 s | 5/12 |
| 4.1.1 callers | 3,136 | 1,136 | 300 | 3,436 | 135.68 s | 10.66 s | 10/12 |

| Codebase | ripgrep tokens | Latent tokens | ripgrep time | Latent time | Exact, rg / Latent |
|---|---:|---:|---:|---:|---:|
| [Express 5.1.0](https://github.com/expressjs/express/tree/v5.1.0/lib) | 1,178 | 1,052 | 42.67 s | 39.39 s | 2/4 · 2/4 |
| [Flask 3.1.2](https://github.com/pallets/flask/tree/3.1.2/src/flask) | 1,426 | 1,186 | 72.53 s | 50.06 s | 2/4 · 4/4 |
| [Requests 2.32.5](https://github.com/psf/requests/tree/v2.32.5/src/requests) | 1,282 | 1,198 | 54.77 s | 46.23 s | 1/4 · 4/4 |

[All model actions, final answers and per-turn usage](task-results.jsonl)

LatentContext used fewer tokens in 12 of 12 pairs and took less time in nine. In all 24 attempts the model issued one search and then answered. Only three pairs had correct answers on both sides. Those pairs took 40.42 s and 937 tokens with LatentContext versus 63.43 s and 1,084 tokens with ripgrep. That subset is too small to extrapolate.

The two LatentContext misses on Express both gave `send.js:161` for the `send` function in `response.js:161`. Six ripgrep misses included imports, and one omitted an invocation. A slow 34.04 s Flask attempt accounted for much of the elapsed-time difference. The second attempt at that same task was slightly faster with ripgrep. Treat the wall times as descriptive observations.

### What the agent did

The local Qwen3-4B-Instruct-2507 agent had to find the start line of a definition and **every direct invocation** in each production source directory. The six cases cover trust configuration and charset handling in Express, endpoint naming and package discovery in Flask, and proxy choice and encoding detection in Requests. Each answer had to match a hand-checked set of file and line pairs exactly. An import counted as a false positive. We ignored order and accepted both plain location lists and the requested `FINAL` prefix.

The [agent loop](tasks.bench.ts) starts from a fresh conversation, with up to five turns. The model generates the tool commands and final answer. It can search an identifier or request a numbered file range. A shared text interface exposes one search backend at a time. The ripgrep arm executes `rg --no-config --no-heading -n -w -F -- NAME .` and strips leading `./`. The LatentContext arm uses the MCP SDK over stdio with `code_explore` in `callers` mode and returns its text content. Both use a 4,000-character tool cap. The tool description changes with the backend. The user prompt and grading rules are identical.

Each tool runs twice on each task. The first tool alternates across tasks and reverses in trial two. Each attempt starts with a fresh index directory. Time starts before MCP launch and ends when the model responds or exhausts its turns. It includes inference, tools and the initial index, which can run during generation. Model loading, checkout, scoring and teardown are excluded. Both arms share one preloaded CPU inference server, serving one request at a time.

Tokens are the sum of llama.cpp's reported prompt and completion tokens over **all** model calls. This includes system instructions, the user prompt, prior turns, tool text fed back to the model, generated commands and final answers. Cached prompt tokens are included once in each reported prompt. Cross-task prompt reuse was disabled. The agent sees a compact search interface, so a client that forwards full MCP schemas or structured results will pay a different cost.

These are six targeted navigation tasks with one model on a shared Linux x64 host. Timings can vary with CPU load. A task may finish quickly with an incorrect answer. We report all attempts and separate accuracy from duration. These measurements do not establish a model's preference between tools, editing or debugging performance, or savings across an entire development session.

### Reproduce the agent runs

Use Bun 1.5.0, ripgrep 15.2.0 and [llama.cpp b13714](https://github.com/ggml-org/llama.cpp/releases/tag/b13714) on Linux x64. The agent used [Qwen3 4B Instruct Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) with temperature 0 and seed 41. The harness verifies each Git revision. Use clean checkouts.

```sh
bun install --ignore-scripts --frozen-lockfile
bun run build
mkdir -p ../lab
git clone --branch v5.1.0 --depth 1 https://github.com/expressjs/express ../lab/express
git clone --branch 3.1.2 --depth 1 https://github.com/pallets/flask ../lab/flask
git clone --branch v2.32.5 --depth 1 https://github.com/psf/requests ../lab/requests
curl -fL 'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf' -o ../lab/qwen.gguf
echo '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597  ../lab/qwen.gguf' | sha256sum -c -
llama-server -m ../lab/qwen.gguf -c 8192 -t 4 -np 1 --port 39876 --host 127.0.0.1 --no-cache-prompt
```

With the server running, use a second terminal in the project root.

```sh
bun benchmarks/tasks.bench.ts > dist/task-results.jsonl
```

## Tool performance by project size

The following measurements come from a separate [three-version run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51864309643). These measure the tools directly. Their token counts cover response text only. **They exclude the model.**

![Linear plots of warm latency, response text and first response time by file count](navigation.svg)

| Files | Bare rg, warm ms | 4.0 default, warm ms | 4.1.0 callers, warm ms | 4.1.1 callers, warm ms | First 4.1.0 → 4.1.1, ms |
|---|---:|---:|---:|---:|---:|
| 24 real | 3.848 | 1.142 | 0.570 | 0.546 | 354 → 363 |
| 64 | 4.205 | 0.935 | 0.980 | 0.751 | 320 → 264 |
| 256 | 4.506 | 1.087 | 0.861 | 0.586 | 534 → 356 |
| 1,024 | 7.789 | 1.939 | 0.613 | 0.506 | 554 → 550 |
| 2,048 | 10.283 | 2.459 | 0.524 | 0.500 | 650 → 659 |
| 4,096 | 15.869 | 3.304 | 0.515 | 0.523 | 839 → 825 |

At 4,096 files, callers used 96.7% less time than a fresh ripgrep process after indexing. It returned 19 text tokens versus 65 for bare ripgrep and 267 for ripgrep with ten lines of context. The entire serialized MCP result averaged 91.7 tokens, exceeding bare ripgrep for clients that forward every field. The first bare search took only 18.25 ms. A one-off search can finish long before the first index is ready.

At that size, 4.0 returned source and graph context. The closer comparison is 4.1.1 source mode, at 0.554 ms and 145 text tokens. The warm 4.1.1 caller mean trailed 4.1.0 by 0.008 ms. Cold indexing improved at 64 and 256 files, with smaller, mixed changes at other sizes.

### Memory and embeddings

Mean milliseconds across three trials. Each version ran identical workloads, including access logging, with the same FP32 MiniLM files. The session test uses 384 events, 128 summaries and an 8,000-token budget. Dense and filtered ranking use a 128-token budget. Hybrid retrieval checks a semantic match and a 64-token budget.

| Operation | Runs per version | 4.0.0 | 4.1.0 | 4.1.1 |
|---|---:|---:|---:|---:|
| Rank 10,000 summaries | 15 | 58.147 | 27.690 | 20.844 |
| Filter 100,000 summaries to 100 | 30 | 1.576 | 0.912 | 0.726 |
| Store among 100,000 summaries | 90 | 0.318 | 0.298 | 0.267 |
| Search 10,000 precomputed vectors | 60 | 5.385 | 5.651 | 5.804 |
| MiniLM write | 96 | 7.780 | 24.721 | 6.694 |
| MiniLM hybrid retrieval | 300 | 6.720 | 7.905 | 3.629 |
| Retrieve from 512 notes | 45 | 58.453 | 6.483 | 6.187 |

The 4.1.0 MiniLM write slowdown reproduced here. The earlier dense and large-index regressions against 4.0 did not reproduce on this runner. Using the same machine and rotating the order, 4.1.1 reduced dense ranking time by 24.7%, MiniLM writes by 72.9% and hybrid retrieval by 54.1% against 4.1.0. Precomputed vector search averaged 2.7% slower, with overlapping trial ranges. Avoid comparing absolute milliseconds to the [earlier report on different hardware](https://github.com/Master0fFate/LatentContext-MCP/tree/v4.1.0/benchmarks).

[Navigation measurements including p95 and full-result tokens](navigation-results.jsonl) · [Memory measurements](memory-results.jsonl)

### Reproduce the version comparison

The [workflow](../.github/workflows/measure.yml) uses a single Linux x64 runner with four AMD EPYC 7763 CPUs, Bun 1.5.0, Node 24.22.3 for v4.0.0 and ripgrep 15.1.0. The order of the three servers rotates by trial. Each gets a new index and a persistent MCP SDK client over stdio. The first request includes launch, handshake and indexing. Source runs after callers on each 4.1 server. Ripgrep launches a fresh process for every search. The OS file cache stays active.

The [fixture](agents.bench.ts) uses 25 distinct queries among the first 32 order/checkout pairs in each generated TypeScript project. The real 24-file v4 source tree uses five hand-checked queries repeated five times per trial. Each method must include the expected definition and caller lines. Extra results are allowed in this tool test. The agent test above grades the final answer more strictly.

From a clean 4.1.1 checkout with Git, jq, curl, Bun, Node and ripgrep available, run

```sh
git worktree add --detach ../lc40 v4.0.0
git worktree add --detach ../lc41 v4.1.0
(cd ../lc40 && bun install --ignore-scripts && bun run build)
(cd ../lc41 && bun install --frozen-lockfile --ignore-scripts && bun run build)
bun install --frozen-lockfile --ignore-scripts
bun run build
export LATENTCONTEXT_BENCH_MODEL="$PWD/dist/qa-model"
bun scripts/qa-model.ts "$LATENTCONTEXT_BENCH_MODEL"
bash benchmarks/compare.sh
```

Use `bun benchmarks/chart.ts` to redraw both SVGs from the committed results. To plot a new run, replace the matching JSONL files in `benchmarks/` with your `dist/` results first. Keep the two task trials and three version trials separate.
