# LatentContext benchmarks

The [v4.2.5 results](graph-v4.2.5.md) cover cached restarts, cold lookups, full indexing and resource use. The [function body comparison](graph-v4.2.5.md#function-body-comparison) and [coding tasks](graph-v4.2.5.md#coding-tasks) compare Latent Context with other tools on Linux.

[Open the README charts](../README.md#performance) · [Download the offline tables and export CSV](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/indexing-v4.2.5.html)

## Two-file coding benchmark

These archived results are from v4.2.0. Across 12 attempts per method, Latent Context used **1,352 fewer tokens (22.2%)** and **7.49 fewer seconds (11.3%)** than ripgrep. It used fewer tokens in 11 pairs and less time in eight. Code Index MCP and ast-grep MCP each solved one more case.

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

Five model and task pairs passed with every tool. On that small subset, Latent Context used 1,186 tokens in 29.02 s, ripgrep 1,626 in 37.01 s, Code Index MCP 2,186 in 54.33 s and ast-grep MCP 1,559 in 38.88 s. The totals above include failed attempts. The smallest model failed every repair, and the two 6/12 methods solved different subsets.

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

## Full graph indexing

See the [v4.2.5 timing tables and methods](graph-v4.2.5.md) and the [v4.2.4 results](graph-v4.2.4.md) for the original restart regressions.

## Cold startup

The results below are from v4.2.3. See the [v4.2.5 comparison](graph-v4.2.5.md) for updated timings on the same repositories.

Median time to the first exact lookup fell **42.3–72.8%** from v4.2.2 across four repositories. It was **47.5–57.3%** below v4.2.0, the last version before automatic language detection.

#### First lookup

| Repository | Tracked files | Exact query | v4.2.0 | v4.2.2 | v4.2.3 | vs v4.2.2 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [date-fns](https://github.com/date-fns/date-fns/tree/a9739fb3e5384a810e90d7376446f6d84ecc5029) | 2,070 | `minutesToHours` | 2.76 s | 2.52 s | **1.45 s** | −42.3% |
| [es-toolkit](https://github.com/toss/es-toolkit/tree/bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a) | 4,916 | `meanBy` | 3.25 s | 3.58 s | **1.63 s** | −54.4% |
| [Prettier](https://github.com/prettier/prettier/tree/4ff5dc540fa09b25fb0c02709d227af5ca53cfbf) | 8,734 | `formatWithCursor` | 3.95 s | 5.52 s | **1.68 s** | −69.5% |
| [Django](https://github.com/django/django/tree/15883bc669303242742a81f06958175dddbb66de) | 6,894 | `get_object_or_404` | 6.14 s | 10.06 s | **2.73 s** | −72.8% |

The requested definitions arrived while the index was building in 24 of 24 v4.2.3 runs. The returned paths and line ranges matched all 15 warm lookups in each run. Completed file and symbol counts matched v4.2.2 on all four repositories.

#### Time through the first source response

Time from launch through the next `source` response fell 12.1% on Prettier and rose 0.8% on Django, 6.2% on es-toolkit and 20.9% on date-fns compared with v4.2.2. The file and symbol counts below are for the two detection-enabled builds.

| Repository | Indexed files | Symbols | v4.2.0 | v4.2.2 | v4.2.3 | vs v4.2.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| date-fns | 1,819 | 5,069 | 2.77 s | 2.52 s | 3.05 s | +20.9% |
| es-toolkit | 2,051 | 3,426 | 3.25 s | 3.59 s | 3.81 s | +6.2% |
| Prettier | 5,724 | 10,003 | 3.96 s | 5.52 s | 4.85 s | -12.1% |
| Django | 2,941 | 45,052 | 6.14 s | 10.07 s | 10.15 s | +0.8% |

#### Warm lookup

| Repository | v4.2.0 | v4.2.2 | v4.2.3 |
| --- | ---: | ---: | ---: |
| date-fns | 2.05 ms | 0.95 ms | 1.39 ms |
| es-toolkit | 1.89 ms | 1.76 ms | 1.67 ms |
| Prettier | 1.64 ms | 1.33 ms | 1.35 ms |
| Django | 1.58 ms | 1.29 ms | 1.94 ms |

### What the clock measures

- **First lookup** runs from just before launching the Linux x64 executable through MCP initialization and the first exact `code_explore` lookup. The full profile is enabled. Each process starts with a fresh home and data directory. OS file caches remain in place.
- **Graph response** uses the same start time and ends when the next `source` request returns. It includes both calls and source rendering. This exposes the cost of finishing background work. It does not time a standalone `source` request or writing the cache to disk.
- **Warm lookup** averages the next 15 exact lookups within each process. Tables show the median of six processes per build and repository. Percent changes use unrounded medians. These are server measurements, independent of model generation or agent repair time.

The first exact batch can use the fast path on an empty index with at least 512 eligible files when a watcher is available. The request must arrive during initial enumeration, contain up to eight distinct names of 3–120 characters each and fit in 512 characters. A byte scan prioritizes paths that can contain a definition or reference. Tree-sitter still validates matching files, including files with unusual or misleading suffixes. A broad query or a request that arrives later can wait for more work.

### Reproduce

Use the linked revisions in clean checkouts named `date-fns`, `es-toolkit`, `prettier` and `django` under one directory. The [harness](coding/cold.py) checks revisions, verifies the expected implementation path, compares all returned definition locations against the warm replies and checks final index sizes and lookup locations across detection-enabled builds. v4.2.0 predates automatic detection, so its coverage can differ.

```sh
for cycle in 1 2; do
  python3 benchmarks/coding/cold.py --cycle "$cycle" --root /path/to/checkouts \
    /path/to/v4.2.0/latentcontext /path/to/v4.2.2/latentcontext /path/to/v4.2.3/latentcontext
done > benchmarks/cold-v4.2.3.jsonl
python3 benchmarks/coding/cold_chart.py
```

The [72 trials](cold-v4.2.3.jsonl) used the published v4.2.0 and v4.2.2 executables and a local Bun 1.5.0 build of the v4.2.3 release candidate on Debian 13, AMD EPYC 9V74, with a four-CPU quota. The final build also fixes directory watching on subsequent Linux rescans. The second cycle reverses the order of the three builds before rotation so each project sees all six orders. Host load varied. Each project uses one exact query, so results will vary with symbol popularity, project layout and disk speed.

## Session memory retrieval

Run `bun run benchmark:retrieval` for the default workload of 384 working notes and 128 summaries. Each retrieval has an 8,000-token budget. The benchmark disables embeddings, performs one warm-up and times the next 15 retrievals.

On Debian 13 x64 with an AMD EPYC 9V74 and Bun 1.5.0, the [v4.2.2 run](retrieval-v4.2.2.jsonl) measured **24.80 ms mean** and **52.40 ms p95**. The [original quick-start benchmark](https://github.com/Master0fFate/LatentContext-MCP/blob/28881318a6c716a967cdafacf9064df3a8d87a81/benchmarks/README.md#example-run) used an earlier release and runtime. These are separate runs and timing depends on the host.
