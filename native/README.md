# Native indexing

The standalone executable embeds one library for its own platform. On a cold scan, the server verifies the cached copy against the embedded bytes before loading it. The library lives under the user's home directory, outside the indexed project. Each worker uses its own parser and query cursor for a batch of files. A read-only cache, a failed load or `LATENTCONTEXT_WASM_ONLY=1` selects WebAssembly. The existing WebAssembly grammars also perform syntax checks during reviews.

## Build and verification

1. Run `bun install --frozen-lockfile --ignore-scripts` and `bun run build` with a C11 compiler available. The [build script](../scripts/parsers.ts) verifies the source archives in [sources.json](sources.json) and compiles the upstream C sources. Archive checksums cover the exact GitHub tarballs. Verify source provenance and review the diff before changing a pin.
2. [compile.c](compile.c) compiles the queries in [code-languages.ts](../src/code-languages.ts) during the build. It emits typed C initializers for the immutable tables the Tree-sitter cursor reads. The generator and [runtime](parser.c) include the same pinned Tree-sitter implementation. The generated tables contain no serialized process pointers. The generator stops on unsupported predicates.
3. Run `bun run test`. The [navigation tests](../tests/navigation.test.ts) compare captures from both engines, including Unicode ranges, invalid input and large result sets. CI sets `LC_REQUIRE_NATIVE=1` to require native loading and repeats the isolated executable test with WebAssembly forced.
4. For a grammar update, compare `bun benchmarks/detection.ts --native /path/to/repo` with `bun benchmarks/detection.ts /path/to/repo`. Run the [graph workflow](../.github/workflows/graph.yml) to check complete indexes, including reference owners. A deliberate change in indexed results needs a reviewed baseline.

The generator depends on Tree-sitter's internal query layout. On a runtime upgrade, inspect the fields read by the query cursor and update the generator with the runtime. Check for changes to predicate semantics, grammar ABI versions, licensing and compiler support. The generated `TREE-SITTER-LICENSES.txt` accompanies the standalone executable.

## Runtime boundary

The native interface borrows the input and result buffers only during a call. It uses UTF-16LE so both engines see the same character offsets and the same byte distances for syntax recovery. The result holds a validity flag and five 32-bit words per capture. The parser reports the required length if the buffer is too small. The binding retries once within its allocation limit and falls back to WebAssembly on overflow.

The language detector can reject an inferred grammar early once every parser stack has encountered an error. When partial definitions may still be useful, the parser finishes the tree. This includes explicitly declared languages and files being edited. Both engines use the same TypeScript code to build definition, reference and caller tuples.
