// Exclude host paths, timestamps, file sizes and worker completion order.
// Retain the graph tuples verbatim, including definition ownership, locations,
// signatures, reference kinds and edges from references to their callers.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { deserialize } from "node:v8";
import type { RefTuple, SymbolTuple } from "../../src/code-parser.js";

const {files, skipped} = deserialize(readFileSync(process.argv[2])) as {
    files: [string, string, number, number, SymbolTuple[], RefTuple[]][];
    skipped: {path: string}[];
};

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
