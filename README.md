<div align="center">

# LatentContext

**Session memory, a knowledge graph, a live code index, and stateful code review for any MCP host.**

[![CI](https://github.com/Master0fFate/LatentContext-MCP/actions/workflows/ci.yml/badge.svg)](https://github.com/Master0fFate/LatentContext-MCP/actions/workflows/ci.yml)
[![GitHub release](https://img.shields.io/github/v/release/Master0fFate/LatentContext-MCP)](https://github.com/Master0fFate/LatentContext-MCP/releases/latest)
[![Bun](https://img.shields.io/badge/built_with-Bun_1.5-282723)](https://bun.sh/)
[![license](https://img.shields.io/github/license/Master0fFate/LatentContext-MCP)](LICENSE)
![platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-informational)

[Quick start](#quick-start) ·
[Code intelligence](#code-intelligence) ·
[Performance](#performance) ·
[Code review](#code-review) ·
[Memory](#memory) ·
[Host setup](#host-setup) ·
[Configuration](#configuration) ·
[Development](#development)

<a href="https://master0ffate.github.io/LatentContext-MCP/#watch">
  <img src="media/latentcontext-v4.2.5.webp" width="720" alt="Watch the LatentContext v4.2.5 demo and benchmarks in 65 seconds">
</a>

[Watch in your browser](https://master0ffate.github.io/LatentContext-MCP/#watch) · [Download MP4 (18.8 MB)](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/LatentContext.mp4)

</div>

---

LatentContext is a local [Model Context Protocol](https://modelcontextprotocol.io/) server. It gives an assistant three things it normally lacks:

- **A memory** that survives the context window: notes, session summaries, a knowledge graph, and optional local embeddings in SQLite.
- **A map of your code**: literal search across UTF-8 files, plus a live tree-sitter index of symbols, calls and references in files with a matching parser.
- **A review ledger**: plan-driven code review with syntax and security checks, caller impact, verdicts, and step tracking.

Everything runs in-process over stdio. No database server, no native build step, no API keys, and no child processes per tool call.

> [!IMPORTANT]
> **Language detection is automatic.** Open a project and use `code_explore`. LatentContext checks file contents, even when a script has an unfamiliar suffix or no extension. [How automatic detection works](#automatic-language-detection) · [See the agent benchmark](#performance).

## Tools at a glance

| Area | Tool | What it does |
| --- | --- | --- |
| 🧭 Code | [`code_explore`](#code_explore) | Finds symbols by name, file, or question. Returns their source, call paths, references, and impact. |
| 🔍 Review | [`review_start`](#code-review) | Registers plan steps and picks a review lens. |
| | [`review_chunk`](#code-review) | Checks a changed chunk and returns a verdict, merged findings, patch hints, and caller context. |
| | [`review_status`](#code-review) | Lists live reviews, or shows one review's steps and open findings. |
| | [`review_end`](#code-review) | Deletes a review and its history. |
| 🧠 Memory | [`session_start`](#memory) | Starts a fresh session and archives the previous one. |
| | [`memory_store`](#memory) | Records a note, decision, fact, or event. |
| | [`memory_retrieve`](#memory) | Returns relevant context within a token budget. |
| | [`memory_compress`](#memory) | Compresses working memory or summaries. |
| | [`memory_forget`](#memory) | Deprecates, corrects, or deletes a memory. |
| | [`memory_status`](#memory) | Reports storage and session statistics. |

## Highlights

| | |
| --- | --- |
| 🧭 **One-call code exploration** | `code_explore` takes symbol names, file names, or a plain question and returns line-numbered source, call paths, references, callees, and impact. |
| ⚡ **Built for speed** | Workers parse changed files with precompiled Tree-sitter queries. A versioned snapshot lets the next process reuse unchanged files. |
| 🔄 **Always current** | Native recursive watchers on Windows and macOS, per-directory watchers on Linux. Only changed files are re-parsed. |
| 🪟 **Quiet on Windows** | Tool calls spawn no processes, so no console windows flash. Worker threads do all the heavy work. |
| 🌍 **Built-in parsers** | TypeScript, TSX, JavaScript, Python, Rust, Go, Java, C#, C, C++, Ruby, PHP, Kotlin, Scala, Lua, Zig, Elixir, Bash, PowerShell. |
| 🔍 **Stateful code review** | Plan steps, review lenses, syntax and security checks in 19 languages, caller impact, verdicts, and patch hints that persist across restarts. |
| 🧠 **Session memory** | Tiered working memory, compression, a knowledge graph, and semantic retrieval within a token budget. |
| 🔌 **Works everywhere** | Portable JSON Schema, tool annotations, output schemas, and server instructions for Claude Code, Claude Desktop, Cursor, VS Code, Windsurf, Codex CLI, Gemini CLI, and more. |

## Quick start

1. Download [v4.2.5](https://github.com/Master0fFate/LatentContext-MCP/releases/tag/v4.2.5) for [Windows x64](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/latentcontext-v4.2.5-windows-x64.zip), [Linux x64 with glibc](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/latentcontext-v4.2.5-linux-x64.tar.gz) or [macOS on Apple Silicon](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/latentcontext-v4.2.5-macos-arm64.tar.gz).
2. Extract `latentcontext` or `latentcontext.exe` to a permanent location. The archive includes the runtime. No separate package manager, Node.js or Bun installation is required.
3. Set your MCP host's command to the absolute path and restart the host. On Windows, for example, use `C:/Tools/LatentContext/latentcontext.exe`.

```json
{
  "mcpServers": {
    "latentcontext": {
      "command": "/absolute/path/to/latentcontext"
    }
  }
}
```

The server communicates over standard input and output. Launch it through your host. Compare the SHA-256 digest of your archive with [`SHA256SUMS`](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/SHA256SUMS). Binaries do not have a publisher certificate or Apple notarization.

### Try session memory

Use the default profile in a test conversation. Ask your host to call these tools in order. `session_start` archives the previous session and starts a fresh one.

```text
session_start {}
memory_store { "memory_type": "event", "content": "The release checklist requires a clean Linux install, a passing smoke test, and a checksum for every published installer." }
memory_retrieve { "query": "release checklist checksum", "token_budget": 500 }
```

The retrieval should include the release checklist you just stored. See [Memory](#memory) for the other memory tools.

### Upgrading from v4.2.x or v4.1.x

Stop the server and replace the executable. Keep your configuration and database. v4.2.5 rebuilds each project’s code index once. Later starts reuse the new snapshot. Local embeddings still require opt-in. On first use, the executable extracts its verified parser library into `~/.cache/latentcontext/` under your home directory. If that location is read-only or the OS blocks loading the library, indexing uses the bundled WebAssembly parsers. Local embeddings still need a writable user cache.

### Upgrading from v4.0

Stop the old server, back up your data directory and replace the old command and arguments with the executable path. The SQLite database stays in place. The code index rebuilds once. **Embeddings now require opt-in.** Set `embedding.provider` to `local` in your [configuration](#configuration) to continue indexing new notes with MiniLM. Stored vectors stay intact. The default works offline.

### Upgrading from v3

Stop all hosts using the project and back up the entire `.latentcontext/` directory (or your configured data directory). Start v4 with the same storage settings. It opens the existing SQLite file, creates session and confidence indexes, and enables write-ahead logging. The first startup can take longer on large databases. Existing session archival rules still apply.

Keep the data directory on local storage with write access for SQLite's `-wal` and `-shm` files. Stop the server before copying a backup. To roll back, restore the pre-upgrade backup before opening v3. Use a separate data directory for each independently running MCP server.

## Code intelligence

### `code_explore`

Start with the smallest answer that serves your task. Batch related names in one request. Exact matches bypass fuzzy search. Call edges are inferred from names, so check ambiguous matches before editing. When `source` finds no symbols it tries a literal text search. Use `text` directly for a string, configuration value or new file format, even if a symbol elsewhere has the same name.

| Task | Request |
| --- | --- |
| Find files by path fragment | `{"mode":"files","query":".wxyz"}` |
| Search any UTF-8 file | `{"mode":"text","query":"deliver-to-moon","scope":"src"}` |
| Read a range by relative path | `{"mode":"read","query":"src/pipeline.wxyz","start_line":2,"max_lines":20}` |
| Inspect only matching lines in named definitions | `{"mode":"edit","query":"dispatch collect","scope":"src","contains":"return"}` |
| Locate definitions | `{"query":"getDb closeDatabase","mode":"lookup"}` |
| Find direct callers | `{"query":"getActiveSession","mode":"callers"}` |
| Inspect code before editing | `{"query":"startSession","mode":"source","token_budget":1200}` |

Each compact caller listing includes up to 40 direct call sites per symbol. The source mode remains the default. It includes line numbers and graph context. The token budget covers returned text. Hosts that also forward structured metadata use more context.

```text
code_explore { "query": "how does createServer register tools" }
code_explore { "query": "UserService.load handleRequest" }
code_explore { "query": "src/server.ts" }
```

| Argument | Default | Purpose |
| --- | --- | --- |
| `query` | required | Symbol names, `Owner.member`, file names, or a question. |
| `root` | client roots | Absolute project directory, to explore a project other than the current one. |
| `mode` | `source` | `files`, `text`, `read`, `edit`, `lookup`, `callers` or `source`. |
| `scope` | project | Relative file or directory for `files`, `text` or `edit`. |
| `contains` | all lines | Keep lines containing this literal in `edit`. |
| `start_line` | `1` | First line to consider per file in `text` or `read`. |
| `max_lines` | `40` / `80` | Total matching lines in `text` or lines in `read`, up to 500. |
| `max_files` | `10` | Maximum files whose source is included. |
| `token_budget` | `8000` | Text budget, 64 to 64,000 tokens. |

`edit` is a read-only view. It resolves exact names independently, preserves file paths and line numbers and reports missing names. Omit `contains` for the definition body. Use `source` when the surrounding logic matters.

**First lookup.** On a fresh index with at least 512 eligible files, send an exact `lookup`, `callers` or `edit` during the initial scan. LatentContext checks the eligible files for those names, parses matching files first and reuses up to 32 MiB of those reads per project for the rest of the graph. The default profile can return `structuredContent.indexBuilding: true` while other files are still being parsed. File and symbol counts then reflect progress. Missing names, fuzzy searches and `source` wait for the full graph.

Exact hits for a name in the same project list implementations before TypeScript declaration files. File path and line number break ties. For fuzzy searches with equal scores, results can vary with the order in which workers finish files. Reopening an unchanged snapshot preserves that order.

**Code-only setup.** Add `"env": {"LATENTCONTEXT_CODE_ONLY":"1"}` alongside `command` for agents that need only `code_explore`. This skips memory database startup, omits structured metadata and loads the project graph on demand. A scoped first edit parses candidate files only. The default profile keeps all 11 tools.

A shortened response for `"referencesTo resolveRef"` shows how the two functions connect in this repository.

```text
75 files, 927 symbols indexed.

## src/code-explore.ts
function referencesTo L111-117 · function resolveRef L95-109
95	export function resolveRef(ref: CodeRef): CodeSymbol[] {
96	    const defs = ref.file.index.defsByName.get(ref.name);
97	    if (!defs) return [];
98	    if (defs.size === 1) return [...defs];
⋮
111	export function referencesTo(symbol: CodeSymbol): CodeRef[] {
112	    const refs = symbol.file.index.refsByName.get(symbol.name);
113	    if (!refs) return [];
114	    const result: CodeRef[] = [];
115	    for (const ref of refs) if (ref.from !== symbol && resolveRef(ref).includes(symbol)) result.push(ref);
116	    return result.sort((a, b) => Number(b.kind === "call") - Number(a.kind === "call"));
117	}

## Call paths
referencesTo → resolveRef

## References and calls
referencesTo ← impactOf src/code-explore.ts:231, explore src/code-explore.ts:462, explore src/code-explore.ts:530, localize src/review.ts:121, (top level) tests/code-cache.test.ts:65, (top level) src/review.ts:3, (top level) tests/code-cache.test.ts:7
referencesTo → Lookup.get src/code-cache.ts:23, resolveRef src/code-explore.ts:95
resolveRef ← referencesTo src/code-explore.ts:115, callees src/code-explore.ts:124
resolveRef → Lookup.get src/code-cache.ts:23, directoryOf src/code-explore.ts:91

## Impact
9 symbols in 6 files reach referencesTo within 3 hops.
```

### Performance

With a saved graph, v4.2.5 cut the median wait for the first full source answer by **32.6–63.0%** versus v4.2.4. It finished sooner in **144 of 144 paired rounds**. All 432 restarts across three versions reopened the index without reparsing a file.

With an empty cache, median time to the first exact lookup fell **6.7–30.5%**. Time to the first source reply with a complete graph fell **1.8–32.9%**. We tested date-fns, es-toolkit, Prettier and Django on Linux x64, macOS arm64 and Windows x64.

[All timings and methods](benchmarks/graph-v4.2.5.md) · [Download the offline report with CSV export](https://github.com/Master0fFate/LatentContext-MCP/releases/download/v4.2.5/indexing-v4.2.5.html)

#### Full index and function body

On Linux x64, Latent Context took **83.5–91.0% less time** than Code Index MCP to start, index the project and return the requested function. Both servers returned every required line. They use different file filters and return different surrounding context. [Compare file counts and repeat requests](benchmarks/graph-v4.2.5.md#function-body-comparison).

<picture>
  <source media="(max-width: 640px)" srcset="benchmarks/coding/indexing-narrow.svg">
  <img width="960" src="benchmarks/coding/indexing.svg" alt="Median seconds for Latent Context and Code Index MCP on Linux. date-fns 0.46 and 3.78, es-toolkit 0.56 and 6.19, Prettier 1.04 and 9.33, Django 2.26 and 13.70.">
</picture>

#### Two-file repairs

Three models each attempted four seeded repairs in date-fns and es-toolkit with each tool. **Latent Context used 22.2% fewer tokens and 15.7% less total time than ripgrep.** Both passed 6 of 12 repairs. Code Index MCP passed 7. Each combination ran once on Linux.

<picture>
  <source media="(max-width: 640px)" srcset="benchmarks/coding/repairs-narrow.svg">
  <img width="960" src="benchmarks/coding/repairs.svg" alt="Latent Context used 4,728 tokens in 75.08 seconds and passed 6 of 12. Ripgrep used 6,080 in 89.07 seconds and passed 6. Code Index MCP used 7,590 in 124.06 seconds and passed 7. Ast-grep MCP used 5,826 in 93.76 seconds and passed 6.">
</picture>

[Results by model and search method](benchmarks/graph-v4.2.5.md#coding-tasks) · [All 48 attempts](benchmarks/agents-v4.2.5.jsonl)

### How it works

1. **Scan and restore.** A worker checks the project tree and nested `.gitignore` files while the server opens the saved index. The first search waits for the file checks.
2. **Detect and parse.** Up to eight workers identify the language of each changed file and extract definitions, calls, imports and type references. On a fresh build, exact lookups get priority.
3. **Search.** The index maps names, parts of names and references to their locations. Exact hits bypass fuzzy ranking. Saved entries turn into objects only when a search or edit needs them.
4. **Connect and render.** A bounded search follows calls between matches. The server reads source from disk, merges line ranges and trims the answer to the token budget.

### Freshness

| Platform | Watcher | On change |
| --- | --- | --- |
| Windows, macOS | One native recursive watcher | Re-parse only the touched files |
| Linux | One watcher per indexed directory | Re-parse only the touched files |
| Any, if watching fails | None | Fast full rescan in a worker before each query |

A `.gitignore` edit or a large burst of changes, such as a branch switch, triggers one rescan. The server saves the index in `<data dir>/code-index/`. On restart it checks the snapshot checksum, version, project root and parser settings, then compares paths, sizes, modification times and change times with the files on disk. Unchanged files skip parsing. A damaged or incompatible snapshot triggers a fresh index. A filesystem that preserves all three metadata fields across an offline edit can hide that change.

### Automatic language detection

The agent sends an ordinary `code_explore` request. There is no setup step for languages. For example, `{"query":"dispatch","mode":"callers"}` can find a definition in `jobs/build.company` and its caller in an extensionless `Start` script. Both need recognizable code in one of the 19 built-in grammars.

- A known filename gives the parser a starting point. When a file has no recognized suffix or the first parse is inconclusive, LatentContext checks interpreter lines such as `#!/usr/bin/env python3`, common editor hints and syntax in the first 8,192 characters.
- The parser checks the full file locally. LatentContext never invokes an interpreter or runs project code for detection. A file with strong language evidence can still yield partial symbols during an edit. Changing the contents triggers another check, even if the filename stays the same.
- Short snippets, mixed languages and closely related syntaxes can be ambiguous. A language without a bundled grammar gets text exploration. Use `files` for a case-insensitive path fragment (`*` lists paths), `text` for case-sensitive literals, and `read` for numbered lines. Default `source` tries literal search when it finds no symbols.

[See the filename-blind check on seven repositories](benchmarks/README.md#automatic-language-detection).

### Built-in parsers and extension mappings

**Optional override.** If detection is ambiguous, you can pin a parser. For example, to force TypeScript for `.custom` and Python for `Jobfile`, add this to the server's environment and restart the host.

```json
{
  "LATENTCONTEXT_EXTENSIONS": "{\".custom\":\"typescript\",\"Jobfile\":\"python\"}"
}
```

Explicit mappings take precedence. Keys with a leading dot map suffixes, including compound ones. Other keys match whole filenames. Matching ignores case. Use the [parser IDs](src/code-languages.ts) such as `javascript`, `csharp` and `cpp`. An alias tells the parser which syntax to expect. A genuinely different language still needs its own grammar for structural analysis.

The index and text tools observe nested `.gitignore` rules and skip common cache directories, links, binary data and common private paths such as `.env` and `*.key`. Keep sensitive data outside the selected root. The scanner caps walks at 200,000 files, skips files over 1,500,000 bytes and clips text excerpts to 500 characters per line. Minified `.min.js` files stay text-only by default. Narrow large requests with `scope` and use `start_line` to continue reading.

| Parser | Built-in extensions and filenames |
| --- | --- |
| TypeScript / TSX | `.ts` `.mts` `.cts` `.tsx` |
| JavaScript | `.js` `.mjs` `.cjs` `.jsx` |
| Python | `.py` `.pyi` |
| Rust | `.rs` |
| Go | `.go` |
| Java | `.java` |
| C# | `.cs` |
| C / C++ | `.c` · `.cc` `.cpp` `.cxx` `.c++` `.h` `.hh` `.hpp` `.hxx` `.ino` |
| Ruby | `.rb` `.rake` `Gemfile` `Rakefile` `Guardfile` |
| PHP | `.php` |
| Kotlin | `.kt` `.kts` |
| Scala | `.scala` `.sc` |
| Lua | `.lua` |
| Zig | `.zig` |
| Elixir | `.ex` `.exs` |
| Bash | `.sh` `.bash` `.bashrc` `.bash_profile` |
| PowerShell | `.ps1` `.psm1` |

### Choosing the project

The project to index is picked in this order:

1. The `root` argument of the call.
2. `LATENTCONTEXT_CODE_ROOT` (several paths may be joined with the platform path delimiter).
3. The roots the MCP client reports.
4. The server's working directory, if it looks like a project (`.git`, `package.json`, `Cargo.toml`, `go.mod`, `pyproject.toml`, and similar).

The home directory and drive roots are never indexed.

## Code review

Four tools run a stateful review against a plan. The model does the judging; the server adds deterministic checks, caller impact from the code index, a verdict, and a ledger that survives restarts.

| Tool | Use | Annotations |
| --- | --- | --- |
| `review_start` | Register plan steps and pick a review lens. Returns the review ID and the lens text. | |
| `review_chunk` | Submit a changed chunk for one step, with your own findings. Returns the verdict, merged findings, patch hints, and caller context. | |
| `review_status` | List live reviews, or show one review's steps, last verdicts, and open findings. | read-only |
| `review_end` | Delete a review and its chunk history. | destructive, idempotent |

```text
review_start { "steps": ["Harden path handling", "Remove shell calls"], "profile": "cybersec-auditor-general-v2.0" }
review_chunk { "review_id": "…", "step": 2, "file": "src/run.ts", "code": "…", "findings": [{ "severity": "high", "category": "logic", "message": "Exit code is ignored.", "line": 4 }] }
```

What `review_chunk` adds on top of your findings:

- **Syntax**: tree-sitter parse errors and missing tokens for all 19 indexed languages.
- **Security**: language-aware rules for `eval`, shell execution, unsafe deserialization, raw HTML sinks, disabled TLS checks, SQL built by interpolation, unbounded C buffer writes, hardcoded secrets, private keys, and AWS keys.
- **Debug leftovers**: `debugger`, `pdb.set_trace()`, `breakpoint()`, and `dbg!`.
- **Patch hints**: exact search and replace pairs, only where a drop-in fix exists (for example `yaml.load(` → `yaml.safe_load(`, or a hardcoded JS secret → `process.env.NAME`).
- **Context**: for each symbol the chunk defines (or the `symbol` you name), its references, first callers, and impact from the code index.

Any `critical` or `high` finding makes the verdict `NEEDS_WORK` and keeps the step `IN_PROGRESS`; otherwise the step is `VALIDATED`. A review is `COMPLETED` when every step is validated. Finding lines are relative to the chunk; context lines are relative to the file. Reviews expire 7 days after their last update.

### Review lenses

A lens is a Markdown prompt that sets what the review looks for. Four ship with the package: `universal-auditor-general-v3` (the default), `cybersec-auditor-general-v2.0`, `performance-reliability-auditor-v2.0`, and `design-audit-director-v2.0`. The `profile` argument is an enum of the available lenses, so hosts show them without an extra tool. Set `LATENTCONTEXT_REVIEW_PROFILES` to a directory of `*.md` files to use your own; the file name is the ID and the first `#` heading is the title.

## Memory

| Tool | Use | Annotations |
| --- | --- | --- |
| `session_start` | Start a session; any active session is archived first. | |
| `memory_store` | Record a note, decision, fact, or event for the active session. | |
| `memory_retrieve` | Retrieve relevant session context within a token budget. | read-only |
| `memory_compress` | Compress working memory or summaries (lossy). | destructive |
| `memory_forget` | Deprecate, correct, or remove a memory. | destructive, idempotent |
| `memory_status` | Report current storage and session statistics. | read-only |

By default `memory_retrieve` ranks active-session notes by query term coverage. For paraphrases, use `"mode": "hybrid"` to blend that score with local embedding similarity. For example, a search for “car maintenance” can find a note about a mechanic repairing an automobile.

```json
{ "query": "car maintenance", "mode": "hybrid", "token_budget": 500, "filters": { "min_confidence": 0.8 } }
```

For semantic search, set `"embedding": {"provider":"local"}` before storing notes. Hybrid mode uses `ranking.semanticWeight` (default 0.4). On first use the local provider fetches Xenova/all-MiniLM-L6-v2 tokenizer files and FP32 weights from Hugging Face into the data directory. To work offline, set `embedding.model` to an absolute directory containing `tokenizer.json`, `tokenizer_config.json` and `onnx/model.onnx`. Inference runs locally on the CPU. The standalone build unpacks its embedded native ONNX Runtime into a versioned folder under `~/.cache/latentcontext/` on first use and verifies its contents before loading. `memory_status` reports embedding availability. A disabled or unavailable model falls back to lexical retrieval. Notes stored without embeddings only contribute lexical matches. Use the same model for storage and retrieval.

Stored notes need at least 10 words; 25 or more are recommended. Working memory is isolated by session ID, and it is archived when a session changes or the server shuts down.

`session_start`, `memory_store`, `memory_retrieve`, `memory_status`, `code_explore`, `review_start`, `review_chunk`, and `review_status` return `structuredContent` that matches a published `outputSchema`.

<details>
<summary><b>Resources and prompts</b></summary>

| URI | Content |
| --- | --- |
| `memory://core` | Persistent Tier 3 core memories. |
| `memory://session/current` | Working memory for the active session. |
| `memory://graph/schema` | Entity types and relation predicates (JSON). |
| `memory://stats` | Storage statistics (JSON). |

`extract_facts`, `compress_session`, and `consolidate_epoch` are prompt templates. They turn text into fact triples, summarize working memory, and merge session summaries.
</details>

## Host setup

<details>
<summary><b>Claude Code</b></summary>

```bash
claude mcp add latentcontext --scope user -- "/absolute/path/to/latentcontext"
```

Use `--scope project` to share the configuration through `.mcp.json`.
</details>

<details>
<summary><b>Claude Desktop</b></summary>

Add the `mcpServers` block from [Quick start](#quick-start) to `claude_desktop_config.json` (Settings → Developer → Edit Config).
</details>

<details>
<summary><b>Cursor</b></summary>

Add the `mcpServers` block to `.cursor/mcp.json` in the project, or to `~/.cursor/mcp.json` for all projects.
</details>

<details>
<summary><b>VS Code (GitHub Copilot)</b></summary>

Create `.vscode/mcp.json`:

```json
{
  "servers": {
    "latentcontext": {
      "type": "stdio",
      "command": "/absolute/path/to/latentcontext"
    }
  }
}
```
</details>

<details>
<summary><b>Windsurf</b></summary>

Add the `mcpServers` block to `~/.codeium/windsurf/mcp_config.json`.
</details>

<details>
<summary><b>Codex CLI</b></summary>

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.latentcontext]
command = "/absolute/path/to/latentcontext"
```
</details>

<details>
<summary><b>Gemini CLI</b></summary>

Add the `mcpServers` block to `~/.gemini/settings.json`, or to `.gemini/settings.json` in the project.
</details>

## Configuration

### Environment variables

| Variable | Effect |
| --- | --- |
| `LATENTCONTEXT_CODE_ONLY` | Set to `1` to expose only `code_explore`. Requires the code index. |
| `LATENTCONTEXT_EXTENSIONS` | Optional JSON object overriding automatic detection for particular suffixes and filenames. |
| `LATENTCONTEXT_CODE_ROOT` | Project directory (or directories) for `code_explore`. Overrides client roots. |
| `LATENTCONTEXT_CODE_INDEX` | Set to `0` or `off` to disable the code index and hide `code_explore`. Reviews then skip caller context. |
| `LATENTCONTEXT_REVIEW_PROFILES` | Directory of `*.md` review lenses. Replaces the bundled lenses. |
| `LATENTCONTEXT_DATA_DIR` | Directory for `memory.db`, `server.log`, and `code-index/`. Overrides every other storage setting. |
| `LATENTCONTEXT_CONFIG` | Path to a `latentcontext.config.json` to load. |
| `LATENTCONTEXT_ALLOW_PROJECT_CONFIG` | Set to `1` to also read `latentcontext.config.json` from the launched project. |
| `LATENTCONTEXT_WASM_ONLY` | Set to `1` to force the bundled WebAssembly parsers for indexing. No compiler is needed to run the executable. |
| `LATENTCONTEXT_HIDE_CONSOLE` | Windows only. Set to `0` to keep the console window visible. |

### Storage

Runtime state is project-local by default:

```text
<launched-project>/.latentcontext/
├── .gitignore      # "*" so the folder never reaches git
├── memory.db
├── server.log
└── code-index/
```

`<launched-project>` is the working directory of the server process. The folder ignores itself, so no repository needs a `.gitignore` entry for it. To share memory across projects, set `LATENTCONTEXT_DATA_DIR`:

```json
{
  "mcpServers": {
    "latentcontext": {
      "command": "latentcontext-mcp",
      "env": { "LATENTCONTEXT_DATA_DIR": "C:/shared/latentcontext" }
    }
  }
}
```

<details>
<summary><b>Configuration file</b></summary>

Point `LATENTCONTEXT_CONFIG` at a JSON file:

```json
{
  "storage": { "dataDir": "./shared-state", "sqliteFile": "memory.db" },
  "embedding": { "provider": "local" }
}
```

A relative `storage.dataDir` resolves against the configuration file. The server also reads `latentcontext.config.json` from the default data directory. A `latentcontext.config.json` in the launched project is ignored unless `LATENTCONTEXT_ALLOW_PROJECT_CONFIG=1` is set. Use `"provider": "none"` to disable embeddings.
</details>

### Logging

Diagnostics go to `server.log` in the data directory. After the MCP handshake, records at `info` and above are also sent as `notifications/message` with logger `latentcontext`. Clients can change the threshold with `logging/setLevel`. Stdout carries only protocol frames, and nothing is written to stderr.

## Development

After a pull request merges into `main`, [GitHub Actions](.github/workflows/merged-branch.yml) deletes its source branch in this repository. It keeps protected branches, branches used by other open pull requests, and branches with newer commits. Fork branches stay untouched.

Use Bun 1.5.0 for development. Native builds also need GCC or Clang on Linux, Xcode Command Line Tools on macOS, or Clang with the Windows SDK and MSVC build tools on Windows. Set `CC` to choose the C compiler. From the repository root, run

```sh
bun install --frozen-lockfile --ignore-scripts
bun run check
bun audit
```

Run `bun run benchmark:retrieval` to reproduce the [session memory benchmark](benchmarks/README.md#session-memory-retrieval).

`bun run build` creates the executable in `dist/`. The build downloads [pinned Tree-sitter sources](native/sources.json) from GitHub, checks each archive against its SHA-256 digest and compiles the 19 grammar queries. It caches the source archives and object files in `dist/native/`. [Build notes](native/README.md) cover query changes and verification.

`bun scripts/build.ts --wasm-only` builds with the existing WebAssembly grammars and skips the C toolchain and source downloads. `bun run dev` also uses WebAssembly. CI tests the native and fallback paths on each platform. Set `LC_MODEL` to a local MiniLM directory to enable the optional semantic retrieval check.

<details>
<summary><b>Grammar sources</b></summary>

The WebAssembly grammars for TypeScript, TSX, JavaScript, Python, Rust, Go, Java, C#, C++, Ruby, PHP, Bash, and PowerShell come from [`@vscode/tree-sitter-wasm`](https://github.com/microsoft/vscode-tree-sitter-wasm). The C, Kotlin, Scala, Lua, Zig, and Elixir grammars in [`grammars/`](grammars) are the prebuilt WebAssembly files published with `tree-sitter-c` 0.24.1, `@tree-sitter-grammars/tree-sitter-kotlin` 1.1.0, `tree-sitter-scala` 0.24.0, `@tree-sitter-grammars/tree-sitter-lua` 0.4.1, `@tree-sitter-grammars/tree-sitter-zig` 1.1.2, and `tree-sitter-elixir` 0.3.5.
</details>

## License

[MIT](LICENSE)
