// Normalize historical tuple caches and current, directly searchable snapshots.
// Exclude root paths, metadata and worker completion order. Include signatures,
// definition ownership, locations, reference kinds and caller links.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { deserialize } from "node:v8";
import { isSnapshot, readSnapshot, restoreSnapshot, type Lookup } from "../../src/code-cache.js";
import { CodeIndex, type CodeRef, type CodeSymbol, splitWords } from "../../src/code-index.js";
import { REF_KINDS, SYMBOL_KINDS } from "../../src/code-languages.js";
import type { RefTuple, SymbolTuple } from "../../src/code-parser.js";

interface Legacy {
    files: [string, string, number, number, SymbolTuple[], RefTuple[]][];
    skipped: {path: string}[];
}

function count<T extends CodeSymbol | CodeRef>(lookup: Lookup<T>): number {
    let size = 0;
    for (const key of lookup.keys()) {
        const items = lookup.get(key)!;
        assert.ok(items.size);
        size += items.size;
    }
    return size;
}

function normalize(bytes: Buffer): Legacy {
    if (!isSnapshot(bytes)) return deserialize(bytes) as Legacy;
    const data = readSnapshot(bytes);
    const index = new CodeIndex(data.root, "");
    restoreSnapshot(index, data);
    // Exercise every saved search list and edge through the actual reader.
    // Checking cardinality as well as membership catches unexpected extras.
    const files: Legacy["files"] = [];
    let words = 0, edges = 0;
    for (const file of index.files.values()) {
        const calls = new Set<CodeRef>();
        const symbols = file.symbols.map((s, i): SymbolTuple => {
            assert.equal(s.ordinal, i);
            assert.equal(s.file, file);
            assert.ok(index.defsByName.get(s.name)?.has(s));
            const keys = splitWords(s.name);
            assert.equal(s.wordCount, keys.length);
            for (const word of keys) assert.ok(index.defsByWord.get(word)?.has(s));
            words += keys.length;
            for (const ref of s.calls) {
                assert.equal(ref.from, s);
                assert.ok(!calls.has(ref));
                calls.add(ref);
            }
            return [s.name, SYMBOL_KINDS.indexOf(s.kind), s.start, s.end, s.owner, s.signature];
        });
        const refs = file.refs.map((ref, i): RefTuple => {
            assert.equal(ref.ordinal, i);
            assert.equal(ref.file, file);
            assert.ok(index.refsByName.get(ref.name)?.has(ref));
            assert.equal(calls.delete(ref), ref.from !== null);
            edges++;
            return [ref.name, REF_KINDS.indexOf(ref.kind), ref.line, ref.from?.ordinal ?? -1];
        });
        assert.equal(calls.size, 0);
        files.push([file.path, file.lang, file.mtimeMs, file.size, symbols, refs]);
    }
    assert.equal(count(index.defsByName), index.symbolCount);
    assert.equal(count(index.defsByWord), words);
    assert.equal(count(index.refsByName), edges);
    return {files, skipped: data.skipped};
}

const {files, skipped} = normalize(readFileSync(process.argv[2]));
const hash = createHash("sha256");
let definitions = 0, references = 0;
files.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
for (const [file, language, , , symbols, refs] of files) {
    hash.update(JSON.stringify([file, language, symbols, refs])).update("\n");
    definitions += symbols.length;
    references += refs.length;
}
hash.update(JSON.stringify(skipped.map(x => x.path).sort()));
console.log(JSON.stringify({
    graphSha256: hash.digest("hex"), references, definitions,
    files: files.length, skipped: skipped.length,
}));
