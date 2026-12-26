# Cached restarts and cold indexing in v4.2.5

Median time from a cached restart through the first complete `source` reply was **32.6–63.0% lower** in v4.2.5 than in v4.2.4 across the 12 combinations of repository and platform. v4.2.5 beat both v4.2.4 and v4.2.3 in **144 of 144 paired rounds**, including the four cases that regressed in the previous report.

The first cold lookup arrived **6.7–30.5% sooner**. Time from a cold launch through the first complete graph and source answer fell **1.8–32.9%**. The server’s internal cold indexing time fell **1.5–27.3%**.

[Offline tables and CSV export](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/indexing-v4.2.5.html) · [Launch and restart run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51894563632) · [Coding run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51894566242) · [Measured server](https://github.com/Master0fFate/LatentContext-MCP/commit/04e692d6bc62767a70d83b7713bd305727d3fc66)

## Reading the results

Each comparison uses one repository and platform. The table gives the number of medians below v4.2.4, the range of changes across those 12 cases, and how often v4.2.5 was lower in the same round. The last column uses v4.2.3 as the baseline. A minus sign means less time. Percentages compare medians before rounding.

| Measurement | Lower medians | Change vs v4.2.4 | Lower paired rounds | Change vs v4.2.3 |
| --- | ---: | ---: | ---: | ---: |
| Cached launch through source | 12/12 | −63.0% to −32.6% | 144 of 144 | −63.0% to −37.6% |
| Cached launch through lookup | 12/12 | −63.4% to −33.0% | 144 of 144 | −63.4% to −38.1% |
| Cold launch through lookup | 12/12 | −30.5% to −6.7% | 247 of 288 | −70.5% to −42.0% |
| Cold launch through source | 12/12 | −32.9% to −1.8% | 251 of 288 | −61.6% to −49.8% |
| Cold indexing only | 12/12 | −27.3% to −1.5% | 244 of 288 | −62.6% to −50.2% |
| Cold launch directly to source | 12/12 | −27.9% to −2.8% | 134 of 144 | −63.4% to −45.6% |
| Warm lookup | 9/12 | −11.6% to +12.0% | 213 of 288 | −15.7% to +18.6% |
| Cached launch through 72 calls | 12/12 | −61.0% to −30.9% | 144 of 144 | −62.7% to −34.5% |
| Calls 2–72 in that session | 10/12 | −8.5% to +4.5% | 89 of 144 | −16.3% to +7.4% |

The tests used native GitHub-hosted runners. Each version occupied each launch position equally often. All six possible orders occurred four times for cold lookup and twice for each other launch sequence. The runs left the operating system’s file cache intact. Short times are particularly sensitive to other work on the host. The startup tests use one initial query per project. Results will vary with hardware, load and query selection.

## Restarting with a saved graph

The [previous report](graph-v4.2.4.md#restarting-with-a-saved-graph) recorded four increases from v4.2.3 to v4.2.4. Those cases are marked † below. The increases did not recur in this run. The table compares all three versions on the same host for each platform. Hardware and load vary between runs.

The timer starts before launching the second process. It includes MCP initialization, opening a saved index, checking the project tree, starting watchers, finding an exact definition and returning its source with the complete graph. **All times below are milliseconds.** The last column counts rounds where v4.2.5 took less time than v4.2.4.

| Platform | Project | v4.2.3 | v4.2.4 | v4.2.5 | vs v4.2.4 | Lower rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 214.7 | 199.6 | **110.2** | −44.8% | 12/12 |
| Linux x64 | es-toolkit | 208.9 | 196.8 | **97.1** | −50.6% | 12/12 |
| Linux x64 | Prettier | 323.7 | 313.3 | **191.1** | −39.0% | 12/12 |
| Linux x64 | Django † | 484.8 | 471.0 | **183.3** | −61.1% | 12/12 |
| macOS arm64 | date-fns † | 168.0 | 164.5 | **94.6** | −42.5% | 12/12 |
| macOS arm64 | es-toolkit | 166.4 | 152.9 | **84.7** | −44.6% | 12/12 |
| macOS arm64 | Prettier | 265.9 | 256.3 | **148.4** | −42.1% | 12/12 |
| macOS arm64 | Django † | 410.2 | 410.2 | **151.9** | −63.0% | 12/12 |
| Windows x64 | date-fns † | 292.0 | 272.6 | **166.7** | −38.9% | 12/12 |
| Windows x64 | es-toolkit | 288.6 | 259.0 | **145.0** | −44.0% | 12/12 |
| Windows x64 | Prettier | 475.4 | 439.6 | **296.4** | −32.6% | 12/12 |
| Windows x64 | Django | 631.2 | 601.1 | **274.4** | −54.3% | 12/12 |

Each of the [432 pairs](restart-v4.2.5.jsonl) started with a fresh process that built and saved an index. The second process used that project, home and database. All 432 restarts parsed zero files and skipped parser initialization. The [restart harness](coding/restart.py) checked definition locations and graph counts. Within each pair, the source and caller text matched exactly and the snapshot kept its size and modification time. Even the smallest paired reduction against v4.2.4 was 43.7 ms.

### Time to the first cached lookup and size on disk

The first lookup stops the restart timer earlier, before requesting `source`. The size counts the code snapshot alone. It fell **13.6–37.8%**. Each arrow in this report runs from v4.2.4 to v4.2.5.

| Platform | Project | First lookup (ms) | Change | Snapshot (MiB) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 198.0 → 109.1 | −44.9% | 2.74 → 1.82 | −33.7% |
| Linux x64 | es-toolkit | 194.9 → 95.7 | −50.9% | 4.32 → 2.69 | −37.8% |
| Linux x64 | Prettier | 309.1 → 187.2 | −39.4% | 3.62 → 3.13 | −13.6% |
| Linux x64 | Django | 469.0 → 180.0 | −61.6% | 15.82 → 12.54 | −20.7% |
| macOS arm64 | date-fns | 163.2 → 93.8 | −42.5% | 2.74 → 1.82 | −33.7% |
| macOS arm64 | es-toolkit | 151.4 → 83.6 | −44.8% | 4.32 → 2.69 | −37.8% |
| macOS arm64 | Prettier | 253.5 → 145.9 | −42.5% | 3.62 → 3.13 | −13.6% |
| macOS arm64 | Django | 407.8 → 149.4 | −63.4% | 15.82 → 12.54 | −20.7% |
| Windows x64 | date-fns | 270.6 → 165.1 | −39.0% | 2.74 → 1.82 | −33.7% |
| Windows x64 | es-toolkit | 256.6 → 143.1 | −44.2% | 4.32 → 2.69 | −37.8% |
| Windows x64 | Prettier | 435.9 → 292.0 | −33.0% | 3.62 → 3.13 | −13.6% |
| Windows x64 | Django | 598.7 → 270.1 | −54.9% | 15.82 → 12.54 | −20.7% |

The server reads packed lists of definitions, name fragments and references while a worker collects file metadata. It constructs objects for the files a query touches. This avoids replaying every definition and call into fresh maps on each startup. The code cache rebuilds once after upgrading.

## Longer sessions

The [session test](coding/sessions.py) launched a process with a saved index and sent 72 serial MCP requests across **32 different source files**. It requested each name and its callers, plus source for every fourth name starting with the first. Median time from launch through the last reply fell **30.9–61.0%**. The last two columns isolate the 71 calls after the first reply. Two of the 12 medians rose. The largest increase was 1.8 ms for Django on Windows x64 (+4.5%).

| Platform | Project | Launch through 72 calls (ms) | Change | Following 71 calls (ms) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 234.1 → 137.9 | −41.1% | 28.8 → 26.4 | −8.5% |
| Linux x64 | es-toolkit | 228.9 → 126.2 | −44.9% | 28.7 → 28.0 | −2.5% |
| Linux x64 | Prettier | 354.1 → 228.3 | −35.5% | 41.1 → 39.8 | −3.1% |
| Linux x64 | Django | 502.6 → 212.1 | −57.8% | 29.2 → 29.6 | +1.4% |
| macOS arm64 | date-fns | 165.5 → 109.8 | −33.7% | 21.5 → 19.8 | −8.1% |
| macOS arm64 | es-toolkit | 165.8 → 101.8 | −38.6% | 22.9 → 21.9 | −4.4% |
| macOS arm64 | Prettier | 297.8 → 192.7 | −35.3% | 36.6 → 33.6 | −8.0% |
| macOS arm64 | Django | 436.2 → 170.1 | −61.0% | 27.7 → 25.8 | −6.7% |
| Windows x64 | date-fns | 302.5 → 200.3 | −33.8% | 39.7 → 37.2 | −6.4% |
| Windows x64 | es-toolkit | 305.2 → 185.6 | −39.2% | 41.7 → 40.4 | −3.2% |
| Windows x64 | Prettier | 486.7 → 336.4 | −30.9% | 51.1 → 48.1 | −5.9% |
| Windows x64 | Django | 648.9 → 306.3 | −52.8% | 39.6 → 41.4 | +4.5% |

This separate run first built one snapshot for each project and version on each platform. It reused the snapshot across 12 restarts and checked that its bytes did not change. The [sampler](coding/digest.ts) takes unique ASCII names with 1–28 references from evenly spaced positions in the sorted vocabulary, advancing past files already used. This keeps caller lists below the 40-site limit. Each version used the same names. The check compared lookup and source locations and sorted caller lines across the **31,104 replies**. It did not require identical surrounding source text. [All 432 sessions and the sampled names](sessions-v4.2.5.jsonl)

## Cold launch

The [cold benchmark](coding/graph.py) used the default 11-tool MCP server over stdio, automatic language detection and a new home and data directory each time. The executable had no saved graph, extracted parser or model cache. The Windows console helper was disabled for all versions. v4.2.3 used its bundled WebAssembly parsers. The harness required native parsing for v4.2.4 and v4.2.5.

### First exact lookup

Each build ran 24 times per repository and platform. The first clock ends when `code_explore` returns the requested implementation in `lookup` mode. The answer can precede full indexing. That happened in **288 of 288** v4.2.5 launches. The largest extra wait in one paired round was 3,549.3 ms for date-fns on Windows x64.

| Platform | Project | v4.2.3 | v4.2.4 | v4.2.5 | vs v4.2.4 | Lower rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 461.6 | 221.0 | **154.8** | −29.9% | 24/24 |
| Linux x64 | es-toolkit | 547.0 | 239.5 | **166.6** | −30.5% | 24/24 |
| Linux x64 | Prettier | 666.6 | 343.8 | **268.6** | −21.9% | 23/24 |
| Linux x64 | Django | 1,083.2 | 399.6 | **319.2** | −20.1% | 24/24 |
| macOS arm64 | date-fns | 389.7 | 274.9 | **198.0** | −28.0% | 17/24 |
| macOS arm64 | es-toolkit | 475.2 | 280.0 | **238.0** | −15.0% | 15/24 |
| macOS arm64 | Prettier | 683.8 | 489.9 | **394.5** | −19.5% | 19/24 |
| macOS arm64 | Django | 1,033.1 | 521.5 | **461.1** | −11.6% | 15/24 |
| Windows x64 | date-fns | 638.3 | 414.9 | **364.1** | −12.2% | 22/24 |
| Windows x64 | es-toolkit | 696.8 | 448.2 | **382.0** | −14.8% | 22/24 |
| Windows x64 | Prettier | 947.8 | 639.5 | **549.9** | −14.0% | 24/24 |
| Windows x64 | Django | 1,393.1 | 624.3 | **582.8** | −6.7% | 18/24 |

### Full graph and source

This timer uses the same start and includes the lookup. It stops when the next `source` response arrives with the full graph complete. It excludes shutdown and snapshot saving. The largest extra wait was 3,613.7 ms in round 14 on Windows x64 with date-fns. The v4.2.5 process took 4,691.2 ms versus 1,077.6 ms in v4.2.4. The other 23 v4.2.5 times for this case were all below 840 ms. The cause of the spike is unknown. All trials are included.

| Platform | Project | v4.2.3 | v4.2.4 | v4.2.5 | vs v4.2.4 | Lower rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 1,277.8 | 641.0 | **567.7** | −11.4% | 22/24 |
| Linux x64 | es-toolkit | 1,498.7 | 749.4 | **670.8** | −10.5% | 24/24 |
| Linux x64 | Prettier | 2,514.5 | 1,344.7 | **1,261.2** | −6.2% | 23/24 |
| Linux x64 | Django | 5,553.8 | 2,769.7 | **2,666.3** | −3.7% | 23/24 |
| macOS arm64 | date-fns | 1,170.1 | 744.0 | **498.9** | −32.9% | 18/24 |
| macOS arm64 | es-toolkit | 1,486.8 | 793.6 | **687.9** | −13.3% | 15/24 |
| macOS arm64 | Prettier | 2,593.9 | 1,538.1 | **1,120.4** | −27.2% | 19/24 |
| macOS arm64 | Django | 6,397.4 | 3,197.7 | **2,455.0** | −23.2% | 22/24 |
| Windows x64 | date-fns | 1,523.5 | 809.0 | **753.1** | −6.9% | 23/24 |
| Windows x64 | es-toolkit | 1,812.8 | 918.6 | **861.3** | −6.2% | 22/24 |
| Windows x64 | Prettier | 3,030.1 | 1,598.5 | **1,507.3** | −5.7% | 22/24 |
| Windows x64 | Django | 6,055.4 | 2,976.2 | **2,922.5** | −1.8% | 18/24 |

### Indexing time and direct source requests

The server’s internal cold timer covers scanning, parser preparation, parsing, graph construction and watch setup. It excludes process startup, response rendering and saving. v4.2.5 also includes the initial cache check in this timer. For restarts the cache check includes the snapshot load, so use the external wall times above to compare cached starts.

A separate group of 12 launches per repository, platform and version asked for `source` immediately, without a preceding priority lookup. Direct request time fell **2.8–27.9%**.

| Platform | Project | Cold indexing (ms) | Change | Direct source (ms) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 531.0 → 508.5 | −4.2% | 622.0 → 549.5 | −11.7% |
| Linux x64 | es-toolkit | 637.0 → 611.5 | −4.0% | 726.3 → 656.2 | −9.7% |
| Linux x64 | Prettier | 1,235.5 → 1,200.5 | −2.8% | 1,332.5 → 1,246.1 | −6.5% |
| Linux x64 | Django | 2,663.5 → 2,609.0 | −2.0% | 2,727.9 → 2,639.8 | −3.2% |
| macOS arm64 | date-fns | 573.0 → 416.5 | −27.3% | 586.1 → 437.9 | −25.3% |
| macOS arm64 | es-toolkit | 680.0 → 600.5 | −11.7% | 648.0 → 502.9 | −22.4% |
| macOS arm64 | Prettier | 1,384.5 → 1,047.5 | −24.3% | 1,094.5 → 835.4 | −23.7% |
| macOS arm64 | Django | 3,069.5 → 2,350.0 | −23.4% | 2,511.3 → 1,811.0 | −27.9% |
| Windows x64 | date-fns | 614.5 → 575.5 | −6.3% | 861.6 → 787.0 | −8.7% |
| Windows x64 | es-toolkit | 729.0 → 700.0 | −4.0% | 1,023.3 → 933.6 | −8.8% |
| Windows x64 | Prettier | 1,404.5 → 1,356.5 | −3.4% | 1,639.4 → 1,558.3 | −4.9% |
| Windows x64 | Django | 2,784.5 → 2,744.0 | −1.5% | 2,941.8 → 2,859.7 | −2.8% |

### Lookups in an already running server

Each round averages the next 15 exact requests after the lookup-first sequence has returned its full source response. v4.2.5 medians ranged from **0.378–0.620 ms**. Three of the 12 medians rose. The largest increase was 0.043 ms for Django on macOS arm64 (+12.0%).

| Platform | Project | v4.2.4 (ms) | v4.2.5 (ms) | Change | Lower rounds |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 0.468 | 0.453 | −3.2% | 20/24 |
| Linux x64 | es-toolkit | 0.492 | 0.460 | −6.5% | 19/24 |
| Linux x64 | Prettier | 0.522 | 0.471 | −9.7% | 21/24 |
| Linux x64 | Django | 0.485 | 0.429 | −11.6% | 24/24 |
| macOS arm64 | date-fns | 0.397 | 0.378 | −4.9% | 14/24 |
| macOS arm64 | es-toolkit | 0.440 | 0.479 | +8.9% | 9/24 |
| macOS arm64 | Prettier | 0.405 | 0.444 | +9.5% | 11/24 |
| macOS arm64 | Django | 0.360 | 0.403 | +12.0% | 13/24 |
| Windows x64 | date-fns | 0.628 | 0.591 | −5.8% | 21/24 |
| Windows x64 | es-toolkit | 0.642 | 0.598 | −6.8% | 18/24 |
| Windows x64 | Prettier | 0.675 | 0.620 | −8.2% | 21/24 |
| Windows x64 | Django | 0.607 | 0.563 | −7.3% | 22/24 |

[All 1,296 cold launches](cold-v4.2.5.jsonl)

## Graph checks

| Project | Tracked files | Scanned | Indexed | Definitions | References | Query |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [date-fns](https://github.com/date-fns/date-fns/tree/a9739fb3e5384a810e90d7376446f6d84ecc5029) | 2,070 | 2,060 | 1,819 | 5,069 | 44,612 | `minutesToHours` |
| [es-toolkit](https://github.com/toss/es-toolkit/tree/bc7eb4fb5ed9cf22b2daa6c8817686c64da62e1a) | 4,916 | 4,912 | 2,051 | 3,426 | 74,296 | `meanBy` |
| [Prettier](https://github.com/prettier/prettier/tree/4ff5dc540fa09b25fb0c02709d227af5ca53cfbf) | 8,734 | 8,703 | 5,724 | 10,003 | 35,792 | `formatWithCursor` |
| [Django](https://github.com/django/django/tree/15883bc669303242742a81f06958175dddbb66de) | 6,894 | 6,889 | 2,941 | 45,052 | 209,640 | `get_object_or_404` |

The four graphs contain **12,535 indexed files, 63,550 definitions and 364,340 references**. After each of 864 lookup-first launches and 432 direct launches, the [graph check](coding/digest.ts) normalized paths and ignored timestamps and worker completion order. Its SHA-256 covers languages, definitions, signatures, ownership, locations, reference kinds, callers and skipped paths. Each repository produced the same digest on every build and platform, including the [published v4.2.4 data](cold-v4.2.4.jsonl).

For v4.2.5 the check also reopens the saved index, verifies membership and counts for every saved name, word and reference, and checks that each link points to the right in-memory caller. Matching the baseline cannot catch errors common to all versions.

### Additional checks

The [three-platform test run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51894563788) passed 63 tests and two additional fallback smoke tests on each OS. The [snapshot tests](../tests/code-cache.test.ts) include lookup order, caller identity, offline changes and recovery from invalid data.

In a separate Linux check, the two releases answered 274 requests per project before shutdown and again in reverse order after restart. This covered all seven `code_explore` modes. All 1,096 v4.2.5 replies matched their pre-restart versions. Ten lookup results differed between independently built v4.2.4 and v4.2.5 graphs on ambiguous queries. Equal scores can leave the last places in a limited result set dependent on file order. With identical file order, a separate comparison of 1,152 queries matched across v4.2.4, v4.2.5 and the reopened v4.2.5 graph.

## CPU time and peak memory

Linux `wait4` measures user and system CPU time summed across threads and maximum resident memory for the standalone process through shutdown, including an extra caller check. Each cell compares the medians from the 12 [restart pairs](restart-v4.2.5.jsonl) per version. The initial process includes the snapshot write. CPU time can exceed wall time.

### Cached process

Restart CPU time fell **36.5–58.4%** and peak resident memory fell **17.6–44.2%**.

| Platform | Project | CPU (ms) | Change | Peak memory (MiB) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 347.5 → 201.0 | −42.2% | 97.4 → 80.3 | −17.6% |
| Linux x64 | es-toolkit | 327.0 → 183.0 | −44.0% | 103.7 → 82.5 | −20.4% |
| Linux x64 | Prettier | 516.5 → 328.0 | −36.5% | 117.8 → 96.5 | −18.1% |
| Linux x64 | Django | 834.0 → 347.0 | −58.4% | 220.2 → 122.8 | −44.2% |

### Initial process

The change in CPU time ranged from −10.1% to −3.9%. The change in peak resident memory ranged from −12.2% to −2.7%.

| Platform | Project | CPU (ms) | Change | Peak memory (MiB) | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Linux x64 | date-fns | 1,880.5 → 1,691.0 | −10.1% | 198.9 → 193.5 | −2.7% |
| Linux x64 | es-toolkit | 2,266.0 → 2,052.0 | −9.4% | 201.9 → 194.4 | −3.7% |
| Linux x64 | Prettier | 3,961.5 → 3,796.0 | −4.2% | 228.7 → 222.1 | −2.9% |
| Linux x64 | Django | 8,655.0 → 8,317.5 | −3.9% | 415.4 → 364.8 | −12.2% |

## Function body comparison

On a separate Linux x64 runner with four Intel Xeon Platinum 8573C vCPUs, Latent Context took **83.5–91.0% less time** than [Code Index MCP](https://github.com/johnhuang316/code-index-mcp/tree/543f028442d98109f8835c42e22b13f870b71be7) to launch, index the project and return a specific function. Each server ran six times per project, alternating order. The [harness](coding/deep.py) checked the file and every requested line against the checkout in all 48 initial and 240 repeat responses.

| Project | Latent Context | Code Index MCP | Time saved | Files, Latent Context | Files, Code Index MCP |
| --- | ---: | ---: | ---: | ---: | ---: |
| date-fns | **0.46 s** | 3.78 s | 87.9% | 1,819 | 1,980 |
| es-toolkit | **0.56 s** | 6.19 s | 91.0% | 2,051 | 4,767 |
| Prettier | **1.04 s** | 9.33 s | 88.9% | 5,724 | 6,960 |
| Django | **2.26 s** | 13.70 s | 83.5% | 2,941 | 3,348 |

The servers use different file filters and return different context. Code Index MCP receives the project path, builds a deep index and takes both file and symbol in `get_symbol_body`. Latent Context receives a symbol in `code_explore` with `mode="source"` and returns surrounding graph context. File counts use each server’s own definition. Use these figures to compare time to a verified answer. The largest gap in coverage was on es-toolkit.

For repeated requests, the table shows the median of six batches of five calls each in an already running server.

| Project | Latent Context | Code Index MCP | Time saved |
| --- | ---: | ---: | ---: |
| date-fns | 0.675 ms | 2.926 ms | 76.9% |
| es-toolkit | 0.762 ms | 3.008 ms | 74.7% |
| Prettier | 1.312 ms | 2.947 ms | 55.5% |
| Django | 0.807 ms | 2.904 ms | 72.2% |

[Raw function body trials](deep-v4.2.5.jsonl)

## Coding tasks

Across 12 attempts per tool, Latent Context used **1,352 fewer tokens (22.2%)** and took **13.99 fewer seconds (15.7%)** than ripgrep. It used fewer tokens in 11 of the 12 matched cases and finished sooner in 10. **Latent Context and ripgrep each passed six repairs. Code Index MCP passed seven.** Ripgrep spent the least time on search alone.

| Tool | Input | Output | Total | Search only | Elapsed | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Latent Context | 4,031 | 697 | 4,728 | 1,097 ms | 75.08 s | 6/12 |
| ripgrep | 5,423 | 657 | 6,080 | 306 ms | 89.07 s | 6/12 |
| Code Index MCP | 6,929 | 661 | 7,590 | 754 ms | 124.06 s | 7/12 |
| ast-grep MCP | 5,229 | 597 | 5,826 | 1,294 ms | 93.76 s | 6/12 |

Each cell below shows total tokens, elapsed time and successful repairs across four attempts. Hardware and tokenizers differ between models. Compare tools within the same row.

| Model | Latent Context | ripgrep | Code Index MCP | ast-grep MCP |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 4B | 963 · 26.05 s · 4/4 | 1,278 · 33.66 s · 4/4 | 1,737 · 49.24 s · 4/4 | 1,228 · 35.39 s · 4/4 |
| Qwen2.5 Coder 3B | 1,533 · 30.62 s · 2/4 | 1,938 · 32.59 s · 2/4 | 2,143 · 41.94 s · 3/4 | 1,822 · 33.64 s · 2/4 |
| LFM2.5 1.2B | 2,232 · 18.41 s · 0/4 | 2,864 · 22.82 s · 0/4 | 3,710 · 32.88 s · 0/4 | 2,776 · 24.73 s · 0/4 |

All four tools passed five of the same model and task combinations. On those five only, Latent Context used 1,186 tokens in 30.13 s, ripgrep 1,626 in 39.92 s, Code Index MCP 2,186 in 58.12 s and ast-grep MCP 1,559 in 41.78 s. The main totals include failures and retries. Latent Context and ripgrep solved different subsets. LFM2.5 did not pass any of these repairs.

The models searched for named functions in date-fns and es-toolkit, inspected results, supplied replacement expressions for two files and could retry one rejected or failing patch. The [harness](coding/run.py) checks the unmodified and deliberately broken versions, then runs [focused tests](coding/checks.ts.txt) after a valid patch. It supplies the production directory, target function names and statement type. These are constrained repairs with seeded bugs. The models could choose batch size but had no shell or choice of search tool.

- The [search adapters](README.md#search-adapters) include code-only `edit` queries, ripgrep 15.1.0, Code Index MCP and ast-grep MCP. Every model saw all four tools in rotating order, one run per combination. Search alone excludes MCP initialization. Elapsed time includes tool startup, search, inference, validation and tests. It excludes checkout preparation, model loading and shutdown.
- The [model setup](coding/setup.sh) pins Q4_K_M weights and llama.cpp b13714. Each model used a separate four-thread Linux runner with a 4,096-token context, temperature zero and seed 42. Qwen3 4B Instruct 2507 and Qwen2.5 Coder 3B Instruct ran on AMD EPYC 9V74 hosts. LFM2.5 1.2B Instruct ran on an AMD EPYC 7763 host.
- Totals add input and generated tokens reported at every model turn, including cached input. The common interface excludes tool discovery. The small sample, constrained prompts, different search context and runner load limit how far the result generalizes.

[All 48 attempts and token counts by turn](agents-v4.2.5.jsonl) · [Coding run](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51894566242) · [Task descriptions](README.md#what-the-agents-did)


## Reproduction

| Platform | Runner image | Kernel | Processor | vCPUs | Memory |
| --- | --- | --- | --- | ---: | ---: |
| Linux x64 | `ubuntu-26.04` | 7.0.0-1024-azure | AMD EPYC 7763 | 4 | 15.6 GiB |
| macOS arm64 | `macos-26-arm64` | 25.6.0 | Apple M1 (Virtual) | 3 | 7.0 GiB |
| Windows x64 | `windows-2025-vs2026` | 10.0.26100 | AMD EPYC 7763 | 4 | 16.0 GiB |

The cold, restart and 72-call session tests ran on the same host for each platform. The [benchmark workflow](../.github/workflows/graph.yml) builds with Bun 1.5.0 and runs Python 3.13 on the native platform. It downloads the published [v4.2.3](https://github.com/Master0fFate/LatentContext-MCP/releases/tag/v4.2.3) and [v4.2.4](https://github.com/Master0fFate/LatentContext-MCP/releases/tag/v4.2.4) archives and verifies their SHA-256 checksums. The [coding workflow](../.github/workflows/coding.yml) runs each model on its own Linux runner. The function body and model comparisons are Linux-only.

An [earlier test build](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51890104357) reduced cached restart time across all 12 cases. Its six direct-source rounds on Prettier under macOS had a 7.8% higher median than v4.2.4. A [second test](https://github.com/Master0fFate/LatentContext-MCP/actions/runs/51892086053) improved direct requests, while the cold launch through source on date-fns under macOS had a 2.5% higher median even though 12 of 18 paired rounds were quicker. The final build streams single-reference matches and uses a third native worker on three-core machines after priority replies. The tables above use all rounds from that build, with the higher trial count for cold launch through source. Different runner loads can affect individual timings.

To rerun locally, extract each version for your platform to its own directory. Use `latentcontext.exe` on Windows. Run from the root of a v4.2.5 checkout with Bun and Python available. The first command downloads missing pinned projects into `dist/repos`. The harness checks for clean checkouts before timing.

```bash
python3 benchmarks/coding/graph.py --root dist/repos --fetch --require-native --trials 24 --direct-trials 12 \
  --output dist/cold.jsonl /path/to/4.2.3/latentcontext /path/to/4.2.4/latentcontext /path/to/4.2.5/latentcontext
python3 benchmarks/coding/restart.py --root dist/repos --trials 12 --output dist/restart.jsonl \
  /path/to/4.2.3/latentcontext /path/to/4.2.4/latentcontext /path/to/4.2.5/latentcontext
python3 benchmarks/coding/sessions.py --root dist/repos --trials 12 --output dist/sessions.jsonl \
  /path/to/4.2.3/latentcontext /path/to/4.2.4/latentcontext /path/to/4.2.5/latentcontext
```

To verify the five published JSONL files in `benchmarks/`, regenerate both README figures and build the self-contained HTML report, run the following command with Python 3.11 or newer. It uses only the standard library. The narrow and wide SVG files are responsive layouts of the same two figures.

```bash
python3 benchmarks/coding/compare.py --report indexing-v4.2.5.html
```
