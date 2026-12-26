# Full graph indexing in v4.2.4

Across four repositories on Linux, macOS and Windows, v4.2.4 cut the median wait for the full graph and first `source` reply by **34.8–52.2%** versus v4.2.3. Median time to the first exact lookup fell **19.5–65.7%**. All 324 completed indexes matched the v4.2.3 graph for their repository. Against v4.2.2, the release before priority lookups, the full graph arrived **24.9–49.7%** sooner and the first lookup arrived **67.8–93.1%** sooner.

![Cold startup by platform and repository](coding/graph.svg)

[Interactive report (HTML)](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.4/indexing-v4.2.4.html) · [GitHub Actions run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51886148965) · [Tested revision](https://github.com/Master0fFate/LatentContext-MCP/commit/1561d35035f2dccaf42f9c74ab2f3b0d175ae0f1) · [All 324 launches](cold-v4.2.4.jsonl) · [Function body comparison](#full-index-and-function-body)

## What the timer includes

The [stdio benchmark](coding/graph.py) launches each standalone executable with a new home and data directory. It uses the default 11-tool MCP server with language detection on. The Windows console helper is disabled for all versions. No application index, extracted parser or embedded model cache is reused. The harness leaves the host filesystem cache intact between trials.

- **First lookup** runs from just before launching the server through its response to `code_explore` with `mode="lookup"`. An early answer must contain the requested implementation. v4.2.4 returned an early answer on **72 of 72** launches.
- **Full graph and source** starts on that same clock and ends when the next `mode="source"` call returns with the graph complete. It includes the first lookup. The server's own **index timer** measures scanning, parsing, graph construction and file watcher setup. It excludes process startup, final response rendering and snapshot writes.
- **Direct source** asks for `source` immediately in a separate process. This tests a client that never requests a priority lookup. The median fell **31.8–50.6%** compared with v4.2.3.
- **Warm lookup** is the mean of 15 subsequent requests per launch. In the lookup-first runs, v4.2.4's medians were 0.45–0.71 ms. Four of the 12 medians increased. The largest increase was 0.29 ms on es-toolkit under macOS.

Each project and platform has six lookup-first trials per version, covering all six possible build orders. Three more launches per version rotate the direct-source order so each build occupies every position once. That gives 216 lookup-first and 108 direct-source launches. All timing tables use medians. Negative changes indicate shorter waits. Changes are computed before rounding.

Pairing trials by project, platform and round, v4.2.4 returned the full graph sooner in **70 of 72** lookup-first pairs and the first lookup sooner in **63 of 72**. The largest first lookup delay was 1165.9 ms on Prettier under macOS arm64. Direct source improved in **34 of 36** pairs. The largest direct source delay was 253.1 ms on es-toolkit under macOS arm64. Individual batches varied. The slowest v4.2.4 warm batch after an initial lookup averaged 1.61 ms per request on es-toolkit under macOS arm64.

The [previous v4.2.3 report](README.md#cold-startup) used different hardware. We downloaded both earlier releases and measured them again on each platform alongside v4.2.4.

## Graph checks

| Project | Tracked files | Scanned | Indexed | Definitions | References | Query |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [date-fns](https://github.com/date-fns/date-fns/tree/a9739fb3e5384a810e90d7376446f6d84ecc5029) | 2,070 | 2,060 | 1,819 | 5,069 | 44,612 | `minutesToHours` |
| [es-toolkit](https://github.com/toss/es-toolkit/tree/bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a) | 4,916 | 4,912 | 2,051 | 3,426 | 74,296 | `meanBy` |
| [Prettier](https://github.com/prettier/prettier/tree/4ff5dc540fa09b25fb0c02709d227af5ca53cfbf) | 8,734 | 8,703 | 5,724 | 10,003 | 35,792 | `formatWithCursor` |
| [Django](https://github.com/django/django/tree/15883bc669303242742a81f06958175dddbb66de) | 6,894 | 6,889 | 2,941 | 45,052 | 209,640 | `get_object_or_404` |

All builds returned the same definition paths and line ranges across cold and warm requests. After the timed calls, the server closed normally. The [digest check](coding/digest.ts) sorted files by project-relative path and hashed the language, definitions, signatures, line ranges, ownership, references, caller links and skipped paths. It excluded root paths, file timestamps, sizes and worker completion order. There was one SHA-256 digest per repository across all three versions and operating systems. Together the four graphs contained 12,535 indexed files, 63,550 definitions and 364,340 references. This verifies consistency with the baseline. It cannot detect a mistake shared by all three versions.

## Results

### Launch to first exact lookup, seconds

| Platform | Project | v4.2.2 | v4.2.3 | v4.2.4 | vs v4.2.3 | vs v4.2.2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 1.25 | 0.45 | **0.22** | −50.7% | −82.3% |
| Linux x64 | es-toolkit | 1.41 | 0.51 | **0.25** | −51.5% | −82.6% |
| Linux x64 | Prettier | 2.58 | 0.66 | **0.35** | −47.4% | −86.5% |
| Linux x64 | Django | 5.33 | 1.07 | **0.37** | −65.7% | −93.1% |
| macOS arm64 | date-fns | 1.65 | 0.63 | **0.42** | −33.3% | −74.6% |
| macOS arm64 | es-toolkit | 1.75 | 0.57 | **0.41** | −26.7% | −76.3% |
| macOS arm64 | Prettier | 2.76 | 0.86 | **0.69** | −19.5% | −75.0% |
| macOS arm64 | Django | 7.37 | 1.81 | **0.80** | −55.7% | −89.1% |
| Windows x64 | date-fns | 1.15 | 0.49 | **0.37** | −24.6% | −67.8% |
| Windows x64 | es-toolkit | 1.36 | 0.58 | **0.41** | −29.9% | −70.1% |
| Windows x64 | Prettier | 2.26 | 0.76 | **0.52** | −31.4% | −77.0% |
| Windows x64 | Django | 4.39 | 1.08 | **0.51** | −52.5% | −88.3% |

### Launch through the first graph-dependent answer, seconds

| Platform | Project | v4.2.2 | v4.2.3 | v4.2.4 | vs v4.2.3 | vs v4.2.2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 1.25 | 1.28 | **0.63** | −50.5% | −49.4% |
| Linux x64 | es-toolkit | 1.41 | 1.49 | **0.75** | −49.4% | −46.7% |
| Linux x64 | Prettier | 2.58 | 2.49 | **1.43** | −42.6% | −44.6% |
| Linux x64 | Django | 5.33 | 5.48 | **2.73** | −50.1% | −48.7% |
| macOS arm64 | date-fns | 1.65 | 1.48 | **0.83** | −44.0% | −49.7% |
| macOS arm64 | es-toolkit | 1.75 | 1.78 | **1.11** | −37.4% | −36.3% |
| macOS arm64 | Prettier | 2.77 | 3.19 | **2.08** | −34.8% | −24.9% |
| macOS arm64 | Django | 7.37 | 7.76 | **3.71** | −52.2% | −49.6% |
| Windows x64 | date-fns | 1.16 | 1.12 | **0.66** | −40.9% | −42.6% |
| Windows x64 | es-toolkit | 1.37 | 1.48 | **0.78** | −47.2% | −42.9% |
| Windows x64 | Prettier | 2.26 | 2.37 | **1.27** | −46.6% | −43.9% |
| Windows x64 | Django | 4.40 | 4.58 | **2.37** | −48.3% | −46.2% |

### Server time spent building the full index, seconds

| Platform | Project | v4.2.2 | v4.2.3 | v4.2.4 | vs v4.2.3 | vs v4.2.2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 1.14 | 1.17 | **0.53** | −55.2% | −53.9% |
| Linux x64 | es-toolkit | 1.31 | 1.38 | **0.64** | −54.0% | −51.4% |
| Linux x64 | Prettier | 2.47 | 2.37 | **1.32** | −44.3% | −46.5% |
| Linux x64 | Django | 5.22 | 5.38 | **2.63** | −51.1% | −49.6% |
| macOS arm64 | date-fns | 1.32 | 1.26 | **0.62** | −50.4% | −52.7% |
| macOS arm64 | es-toolkit | 1.54 | 1.64 | **0.96** | −41.7% | −37.7% |
| macOS arm64 | Prettier | 2.62 | 3.02 | **1.81** | −40.2% | −31.0% |
| macOS arm64 | Django | 7.23 | 7.53 | **3.48** | −53.7% | −51.8% |
| Windows x64 | date-fns | 1.00 | 0.97 | **0.51** | −47.4% | −49.1% |
| Windows x64 | es-toolkit | 1.19 | 1.29 | **0.63** | −51.3% | −47.1% |
| Windows x64 | Prettier | 2.05 | 2.21 | **1.12** | −49.4% | −45.6% |
| Windows x64 | Django | 4.25 | 4.42 | **2.21** | −50.1% | −48.0% |

### Launch to source with no preceding lookup, seconds

| Platform | Project | v4.2.2 | v4.2.3 | v4.2.4 | vs v4.2.3 | vs v4.2.2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 1.23 | 1.22 | **0.64** | −47.8% | −48.5% |
| Linux x64 | es-toolkit | 1.42 | 1.46 | **0.74** | −49.3% | −47.9% |
| Linux x64 | Prettier | 2.50 | 2.41 | **1.31** | −45.7% | −47.6% |
| Linux x64 | Django | 5.30 | 5.48 | **2.71** | −50.6% | −48.9% |
| macOS arm64 | date-fns | 1.54 | 1.40 | **0.81** | −41.9% | −47.3% |
| macOS arm64 | es-toolkit | 1.50 | 1.50 | **0.89** | −40.9% | −40.9% |
| macOS arm64 | Prettier | 2.79 | 3.17 | **1.87** | −41.0% | −32.9% |
| macOS arm64 | Django | 7.40 | 7.53 | **4.05** | −46.2% | −45.2% |
| Windows x64 | date-fns | 1.17 | 1.12 | **0.76** | −31.8% | −34.6% |
| Windows x64 | es-toolkit | 1.33 | 1.34 | **0.89** | −33.9% | −33.4% |
| Windows x64 | Prettier | 2.21 | 2.22 | **1.37** | −38.3% | −38.1% |
| Windows x64 | Django | 4.62 | 4.51 | **2.44** | −45.8% | −47.1% |

### Warm lookup after the graph response, milliseconds

| Platform | Project | v4.2.2 | v4.2.3 | v4.2.4 | vs v4.2.3 | vs v4.2.2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 0.433 | 0.497 | **0.455** | −8.5% | +5.1% |
| Linux x64 | es-toolkit | 0.453 | 0.494 | **0.504** | +1.9% | +11.3% |
| Linux x64 | Prettier | 0.484 | 0.531 | **0.540** | +1.7% | +11.5% |
| Linux x64 | Django | 0.446 | 0.498 | **0.451** | −9.5% | +1.1% |
| macOS arm64 | date-fns | 0.449 | 0.896 | **0.513** | −42.8% | +14.3% |
| macOS arm64 | es-toolkit | 0.427 | 0.419 | **0.706** | +68.5% | +65.1% |
| macOS arm64 | Prettier | 0.706 | 0.720 | **0.570** | −20.8% | −19.2% |
| macOS arm64 | Django | 0.573 | 0.579 | **0.489** | −15.5% | −14.6% |
| Windows x64 | date-fns | 0.469 | 0.479 | **0.472** | −1.4% | +0.7% |
| Windows x64 | es-toolkit | 0.451 | 0.497 | **0.483** | −2.8% | +7.1% |
| Windows x64 | Prettier | 0.494 | 0.507 | **0.527** | +3.9% | +6.6% |
| Windows x64 | Django | 0.449 | 0.493 | **0.455** | −7.7% | +1.3% |

## Restarting with a saved graph

The [restart test](coding/restart.py) launched a fresh server, requested `lookup` and `source`, then let that process exit and save the graph. A second process used the same home, project and snapshot. All **144 restarts** returned the same lookup locations and graph counts as their initial launch, with **zero files reparsed**. Each version went first in three of the six rounds per project and platform.

[Restart run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51886146242) · [Tested revision](https://github.com/Master0fFate/LatentContext-MCP/commit/1561d35035f2dccaf42f9c74ab2f3b0d175ae0f1) · [All 144 launch pairs](restart-v4.2.4.jsonl)

The table measures time from launching the second process through the full `source` reply. This includes the first lookup, snapshot loading, the filesystem scan and watcher setup. The cold indexing optimization helps most when files need parsing. On an unchanged tree, the server skips parser setup. Median restart time fell in eight of the 12 comparisons. The largest increase was 31.9 ms on Django under macOS arm64.

| Platform | Project | v4.2.3 | v4.2.4 | Change |
| --- | --- | ---: | ---: | ---: |
| Linux x64 | date-fns | 180.1 ms | **169.1 ms** | −6.1% |
| Linux x64 | es-toolkit | 179.9 ms | **158.3 ms** | −12.0% |
| Linux x64 | Prettier | 280.2 ms | **259.4 ms** | −7.4% |
| Linux x64 | Django | 432.9 ms | **435.6 ms** | +0.6% |
| macOS arm64 | date-fns | 138.3 ms | **141.9 ms** | +2.6% |
| macOS arm64 | es-toolkit | 144.0 ms | **129.8 ms** | −9.9% |
| macOS arm64 | Prettier | 225.6 ms | **212.9 ms** | −5.6% |
| macOS arm64 | Django | 344.1 ms | **376.0 ms** | +9.3% |
| Windows x64 | date-fns | 289.7 ms | **297.4 ms** | +2.7% |
| Windows x64 | es-toolkit | 287.8 ms | **273.8 ms** | −4.9% |
| Windows x64 | Prettier | 471.3 ms | **442.1 ms** | −6.2% |
| Windows x64 | Django | 647.6 ms | **613.5 ms** | −5.3% |

### CPU time and peak memory on Linux

The Linux test also collected per-process usage with `wait4`. Each row gives medians from the **initial** process in the restart test, including shutdown and the snapshot write. CPU time sums user and system time across threads. Peak memory is the maximum resident set size. Both figures depend on the machine, worker count and workload. Compared with v4.2.3, the cold processes used **49.8–57.0% less CPU time** and **4.8–34.7% less peak memory**.

| Project | v4.2.3 peak | v4.2.4 peak | Change | v4.2.3 CPU | v4.2.4 CPU | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| date-fns | 250.1 MiB | **200.6 MiB** | −19.8% | 3.41 s | **1.47 s** | −57.0% |
| es-toolkit | 314.7 MiB | **207.4 MiB** | −34.1% | 3.99 s | **1.77 s** | −55.6% |
| Prettier | 365.5 MiB | **238.6 MiB** | −34.7% | 6.49 s | **3.17 s** | −51.1% |
| Django | 452.0 MiB | **430.3 MiB** | −4.8% | 13.66 s | **6.86 s** | −49.8% |

## Full index and function body

In a separate Linux x64 test, Latent Context took **82.8–90.3% less time** than Code Index MCP to start, build a full index and return the requested function body. Both servers returned every required line. Their file filters and additional output differ.

![Median cold launch, indexing and function body retrieval in seconds](coding/deep.svg)

[Paired trials](deep-v4.2.4.jsonl) · [Harness](coding/deep.py) · [Code Index MCP revision](https://github.com/johnhuang316/code-index-mcp/tree/543f028442d98109f8835c42e22b13f870b71be7)

| Project | Latent files | Peer files | Latent cold | Peer cold | Time saved | Latent warm | Peer warm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| date-fns | 1,819 | 1,980 | 0.49 s | 3.59 s | 86.4% | 0.66 ms | 2.88 ms |
| es-toolkit | 2,051 | 4,767 | 0.58 s | 5.97 s | 90.3% | 0.79 ms | 2.77 ms |
| Prettier | 5,724 | 6,960 | 1.06 s | 9.02 s | 88.2% | 1.24 ms | 2.91 ms |
| Django | 2,941 | 3,348 | 2.24 s | 12.98 s | 82.8% | 0.74 ms | 2.88 ms |

Code Index MCP’s `build_deep_index` call uses the default worker settings. Its `get_symbol_body` call receives the implementation path and symbol name. Latent Context gets the symbol name in a single `code_explore` request with `mode="source"` and returns graph context as well. Each server uses a fresh temporary directory and its normal file filters. The file columns show each server's own counts. They can include different file types.

The two servers alternate positions on one Linux x64 runner over six rounds per repository. The cold clock covers process launch through the source response. Each launch also includes five warm requests. All 48 cold and 240 warm responses contained the required source lines from the pinned files. This comparison measures a specific indexing and retrieval task. It does not measure text-only search, model tokens or end-to-end software repairs. The [two-file coding benchmark](README.md#two-file-coding-benchmark) covers separate agent tasks.

## Reproduction

Run [Graph and cold lookup benchmarks](../.github/workflows/graph.yml) and select `all` for both suites. The [cold run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51886148965) and [restart run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51886146242) tested [the same revision](https://github.com/Master0fFate/LatentContext-MCP/commit/1561d35035f2dccaf42f9c74ab2f3b0d175ae0f1) on separate runners. The workflow verifies the published v4.2.2 and v4.2.3 archives, builds the candidate with Bun 1.5.0 and requires native parsing. Each platform uses one runner for all its version comparisons. The peer comparison runs on a separate Linux machine.

The Linux runner reported four logical CPUs on an AMD EPYC 7763 and 15.6 GiB of RAM. macOS used a virtual Apple M1 with three CPUs and 7 GiB. Windows used four CPUs on an AMD EPYC 9V74 with 16 GiB. The Linux runner for the Code Index MCP comparison reported four CPUs on an Intel Xeon Platinum 8573C with 15.6 GiB. Host processors and load can vary between runs.

The restart suite ran on separate hosts. Linux reported four CPUs on an AMD EPYC 9V74 with 15.6 GiB RAM. macOS used a virtual Apple M1 with three CPUs and 7 GiB. Windows used four CPUs on an AMD EPYC 7763 with 16 GiB.

For a local comparison, use Bun 1.5.0, Git, Python 3 and the three executable paths. The harness fetches missing checkouts at the commits linked above. Existing checkouts must match and be clean. The results are sensitive to runner load, storage, project layout and the selected name. Each project uses one exact query.

```sh
python3 benchmarks/coding/graph.py --fetch --root /tmp/lc-projects --require-native \
  --output /tmp/graph.jsonl /path/to/4.2.2/latentcontext \
  /path/to/4.2.3/latentcontext /path/to/4.2.4/latentcontext

python3 benchmarks/coding/restart.py --root /tmp/lc-projects --output /tmp/restart.jsonl \
  /path/to/4.2.3/latentcontext /path/to/4.2.4/latentcontext
```

To regenerate the two charts, concatenate the three platform JSONL files into `benchmarks/cold-v4.2.4.jsonl`, save `deep.jsonl` as `benchmarks/deep-v4.2.4.jsonl` and run `python3 benchmarks/coding/graph_chart.py`. Combine the three `restart-*.jsonl` files into `benchmarks/restart-v4.2.4.jsonl` and add `--report indexing-v4.2.4.html` to generate the offline report. The script checks the trial order, graph digests, response locations and snapshot reuse.
