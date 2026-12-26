# Two-file coding benchmark

Across 12 attempts per method, Latent Context used **1,352 fewer tokens (22.2%)** and **7.49 fewer seconds (11.3%)** than ripgrep. It used fewer tokens in 11 pairs and less time in eight. Code Index MCP and ast-grep MCP each solved one more case.

![Total model tokens, elapsed seconds and successful repairs for each search method](coding/agents.svg)

[Download the filterable report](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.0/report.html) · [Per-turn usage, actions and outcomes](coding/results.jsonl) · [Measured run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51867735865)

| Search tool | Input | Output | Total | Elapsed | Median per attempt | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Latent Context | 4,031 | 696 | 4,727 | 58.54 s | 4.68 s | 6/12 |
| ripgrep | 5,423 | 656 | 6,079 | 66.03 s | 4.98 s | 6/12 |
| Code Index MCP | 6,929 | 673 | 7,602 | 93.34 s | 6.20 s | 7/12 |
| ast-grep MCP | 5,233 | 654 | 5,887 | 71.54 s | 5.55 s | 7/12 |

Latent Context used **37.8% fewer tokens** than Code Index MCP and **19.7% fewer** than ast-grep MCP. It returned 1,794 characters of evidence versus 4,542 with ripgrep. The shared instructions, model output and retries explain why shorter evidence translates into a smaller saving across the whole interaction. Ripgrep had the quickest raw lookup, 267 ms total versus 1,349 ms for Latent Context, including the latter's on-demand parsing.

### How much did the model matter?

Each cell gives total tokens, elapsed time and repairs passed across four attempts.

| Model | Latent Context | ripgrep | Code Index MCP | ast-grep MCP |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 4B Instruct 2507 | 963 · 26.30 s · 4/4 | 1,278 · 33.20 s · 4/4 | 1,737 · 49.09 s · 4/4 | 1,228 · 34.86 s · 4/4 |
| Qwen2.5 Coder 3B Instruct | 1,533 · 21.51 s · 2/4 | 1,938 · 21.35 s · 2/4 | 2,143 · 26.88 s · 3/4 | 1,848 · 22.82 s · 3/4 |
| LFM2.5 1.2B Instruct | 2,231 · 10.74 s · 0/4 | 2,863 · 11.48 s · 0/4 | 3,722 · 17.37 s · 0/4 | 2,811 · 13.87 s · 0/4 |

Five model and task pairs passed with every tool. On that small subset, Latent Context used 1,186 tokens in 29.02 s, ripgrep 1,626 in 37.01 s, Code Index MCP 2,186 in 54.33 s and ast-grep MCP 1,559 in 38.88 s. Failures are included in the main chart. The smallest model failed every repair, and the two 6/12 methods solved different subsets.

### Why there are two runs

The [initial run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51866974035) used eager indexing and a narrower validator. It rejected some equivalent arithmetic using local variables and some responses with trailing delimiters. The final run allows those expressions and strips trailing separators for all four tools. It also defers graph construction for scoped code-only edits. These changes and different runner loads prevent isolating the effect of indexing from the change between rounds. [Initial per-turn records](coding/initial.jsonl) are preserved separately.

| First run | Total tokens | Elapsed | Passed |
| --- | ---: | ---: | ---: |
| Latent Context | 5,224 | 98.41 s | 4/12 |
| ripgrep | 6,719 | 75.97 s | 4/12 |
| Code Index MCP | 7,992 | 101.16 s | 6/12 |
| ast-grep MCP | 6,828 | 86.74 s | 3/12 |

## What the agents did

Each model got four issues. Each issue named two functions and the type of statement to change. The agent chose a single or batched search, inspected both implementations, then wrote two replacement expressions. The harness applied them to a disposable checkout, executed [focused tests](coding/checks.ts.txt) with Bun and allowed one retry after a rejected patch or failed test. A pass requires both fixes. The harness first checks that clean upstream passes and that the seeded version fails.

| Pinned project | Tracked files | Two-file repairs |
| --- | ---: | --- |
| [date-fns](https://github.com/date-fns/date-fns/tree/a9739fb3e5384a810e90d7376446f6d84ecc5029) | 2,070 | Truncate negative durations correctly in `minutesToHours` and `secondsToMinutes`. Restore strict ordering in `isBefore` and `isAfter`. |
| [es-toolkit](https://github.com/toss/es-toolkit/tree/bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a) | 4,916 | Fix denominators in `mean` and `meanBy`. Remove offsets from `sum` and `sumBy`. |

These are constrained model-driven repairs on real TypeScript projects. The harness supplies the production directory, limits search to the two target names and restricts edits to arithmetic and identifiers from the task. This tests a particular edit workflow. The bugs are seeded, the models have no shell, and the checks cover selected behavior. Results cannot establish a general coding success rate, full upstream compatibility or agent tool preference.

### Search adapters

All adapters must return both paths and faulty statements. Each tool uses its own retrieval method. The context around a line can help a model or cost extra tokens. Different query choices, including tighter ripgrep filters, can change the ranking.

| Tool | What reaches the model |
| --- | --- |
| Latent Context | Code-only MCP `code_explore`, `edit` with the requested statement literal, names, relative paths and numbered matching lines. |
| ripgrep 15.1.0 | `rg --heading --sort path -n -A 6 -g '*.ts'` against exported function declarations. |
| [Code Index MCP](https://github.com/johnhuang316/code-index-mcp/tree/543f028442d98109f8835c42e22b13f870b71be7) | `search_code_advanced` with the same declaration pattern, six context lines on each side and compact file and line output. |
| [ast-grep MCP](https://github.com/ast-grep/ast-grep-mcp/tree/db0ab0969b4f7e69f6a6fc4362313008a5811db1) | `find_code_by_rule` with exact TypeScript function names and whole declarations. Absolute checkout prefixes removed. CLI 0.51.4. |

### Accounting and reproduction

Each model ran on its own GitHub-hosted Linux CPU runner. All four methods rotated order on that runner. Each attempt starts a fresh search process. [Setup](coding/setup.sh) pins checkout revisions, model hashes and llama.cpp b13714. The three Q4_K_M models ran at temperature zero with seed 42, four inference threads and a 4,096-token context.

- Total tokens sum reported input and output on every turn, including repeated or cached input. The models have different tokenizers. The common agent interface excludes native MCP tool definitions.
- Elapsed time sums individual attempts including initialization, model inference, search, patch validation, tests and retries. It excludes model loading, copying, controls and teardown. Startup and inference can overlap with indexing. Each combination ran once per round. Runner speed and load affect timing.
- Reproduce via [Coding benchmark](../.github/workflows/coding.yml) in GitHub Actions. For a local Linux run, build with Bun, export `LC_LAB` to an empty scratch directory, run `bash benchmarks/coding/setup.sh qwen`, then follow the workflow's llama-server and `python3 benchmarks/coding/run.py --model qwen` commands. `--validate` runs all adapters and controls without inference. Concatenate the three model JSONL outputs into `benchmarks/coding/results.jsonl` and run `python3 benchmarks/coding/chart.py` to regenerate both graphics.

### Separate measurement of tool discovery

| Profile | Tools | Input definitions | Raw tools/list | Server instructions |
| --- | ---: | ---: | ---: | ---: |
| 4.1.1 full | 11 | 1,535 | 4,190 | 242 |
| 4.2 full | 11 | 1,647 | 4,302 | 249 |
| 4.2 code-only | 1 | 304 | 339 | 59 |

The optional profile reduces input definition tokens by **80.2%** versus the previous full suite by omitting review and memory. The default profile grows by 112 tokens. These cl100k counts describe separate representations. Hosts decide what to send to their model. No discovery savings were added to the agent totals.

Run `LC_PREVIOUS=/path/to/old/latentcontext bun benchmarks/coding/profile.ts` with the new build in `dist/`. [Raw discovery data](coding/discovery.jsonl) · [Earlier navigation and memory benchmarks](https://github.com/Master0fFate/LatentContext-MCP/tree/v4.1.1/benchmarks). The earlier 11.6% measured a different navigation task and model.

## Automatic language detection

[Run the filename-blind check](detection.ts) with `bun benchmarks/detection.ts /path/to/checkout`. The benchmark first uses the built-in extension table to parse each eligible file. It copies identical bytes to a temporary directory under a numeric name with no extension, then uses the automatic indexer. A match means the **same symbol name and start line in the same file**. Duplicates at a single location count once. Missed and additional definitions are reported separately.

| Project | Files | Reference definitions | Recovered | Extra |
| --- | ---: | ---: | ---: | ---: |
| [Flask](https://github.com/pallets/flask/tree/3.1.2) | 84 | 1,709 | 1,709 | 0 |
| [Requests](https://github.com/psf/requests/tree/v2.32.5) | 36 | 855 | 855 | 0 |
| [Express](https://github.com/expressjs/express/tree/v5.1.0) | 142 | 285 | 285 | 0 |
| [date-fns](https://github.com/date-fns/date-fns/tree/a9739fb3e5384a810e90d7376446f6d84ecc5029) | 1,819 | 5,069 | 5,069 | 0 |
| [es-toolkit](https://github.com/toss/es-toolkit/tree/bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a) | 2,049 | 3,411 | 3,411 | 0 |
| [Code Index MCP](https://github.com/johnhuang316/code-index-mcp/tree/543f028442d98109f8835c42e22b13f870b71be7) | 173 | 1,987 | 1,964 | 0 |
| [ast-grep MCP](https://github.com/ast-grep/ast-grep-mcp/tree/db0ab0969b4f7e69f6a6fc4362313008a5811db1) | 4 | 91 | 91 | 0 |
| **Total** | 4,307 | 13,407 | 13,384 | 0 |

The first five repositories informed development. For example, the [first check of Flask, Requests and Express](coding/detection-initial.jsonl) exposed Python docstrings that resembled Markdown and JavaScript strings that resembled PowerShell commands. The last two projects were added as further checks. [Detailed final counts and example misses](coding/detection.jsonl).

This measures how much of the original definition index survives removing filename information. Related languages can produce the same symbols, and the original index can itself miss definitions. The counts do not measure exact language identification, call-graph precision or the handling of arbitrary prose. Files without a built-in filename mapping are outside this comparison. Separate [parser fixtures](../tests/navigation.test.ts) exercise all 19 grammars with custom suffixes, and [stdio tests](../tests/detection.test.ts) cover an extensionless script, a misleading filename, live changes and text fallback.

For timing, put the two pinned checkouts under `LC_LAB` and run `python3 benchmarks/coding/index_timing.py /path/to/old/latentcontext /path/to/new/latentcontext`. It alternates binary order over four trials. The cold measurement includes process launch, initialization, indexing and the first lookup. Each warm measurement averages the next 15 lookups on that same process. A fresh data directory isolates the index cache. OS disk caching and runner load can still affect results.

## Session memory retrieval

Run `bun run benchmark:retrieval` for the default workload of 384 working notes and 128 summaries. Each retrieval has an 8,000-token budget. The benchmark disables embeddings, performs one warm-up and times the next 15 retrievals.

On Debian 13 x64 with an AMD EPYC 9V74 and Bun 1.5.0, the [v4.2.2 run](retrieval-v4.2.2.jsonl) measured **24.80 ms mean** and **52.40 ms p95**. The [original quick-start benchmark](https://github.com/Master0fFate/LatentContext-MCP/blob/28881318a6c716a967cdafacf9064df3a8d87a81/benchmarks/README.md#example-run) used an earlier release and runtime. These are separate runs and timing depends on the host.
