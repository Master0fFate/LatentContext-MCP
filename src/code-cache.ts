import { deserialize, serialize } from "node:v8";
import type { CodeFile, CodeIndex, CodeRef, CodeSymbol } from "./code-index.js";
import { REF_KINDS, SYMBOL_KINDS, type LanguageId } from "./code-languages.js";
import type { ScanEntry } from "./code-scan.js";

// A posting list stores a count followed by (file number, ordinal within file)
// pairs. Each key can be queried directly on restart. Edits and lookups turn
// only the lists they touch into mutable sets, in their original order.
interface Postings {
    offsets: Map<string, number>;
    entries: Uint32Array;
}

export class Lookup<T extends CodeSymbol | CodeRef> {
    private lists = new Map<string, number | Set<T>>();
    private source?: { entries: Uint32Array; files: CodeFile[]; at: (file: CodeFile, ordinal: number) => T };

    restore({offsets, entries}: Postings, files: CodeFile[], at: (file: CodeFile, ordinal: number) => T): void {
        this.lists = offsets;
        this.source = {entries, files, at};
    }

    get(key: string): Set<T> | undefined {
        const value = this.lists.get(key);
        if (typeof value !== "number") return value;
        const {entries, files, at} = this.source!;
        const items = new Set<T>();
        let pos = value + 1;
        for (let i = 0; i < entries[value]; i++) items.add(at(files[entries[pos++]], entries[pos++]));
        this.lists.set(key, items);
        return items;
    }

    keys() { return this.lists.keys(); }
    has(key: string) { return this.lists.has(key); }
    set(key: string, items: Set<T>) { this.lists.set(key, items); }
    delete(key: string) { this.lists.delete(key); }

    clear(): void {
        this.lists.clear();
        this.source = undefined;
    }

    pack(files: Map<CodeFile, number>, total: number): Postings {
        const offsets = new Map<string, number>();
        const entries = new Uint32Array(this.lists.size + 2 * total);
        let i = 0;
        for (const [key, items] of this.lists) {
            offsets.set(key, i);
            if (typeof items === "number") {
                // Untouched lists can be copied without instantiating any
                // objects. Adds/removals can shift a file's row number.
                const old = this.source!;
                const count = old.entries[items];
                entries[i++] = count;
                let pos = items + 1;
                for (let n = 0; n < count; n++) {
                    entries[i++] = files.get(old.files[old.entries[pos++]])!;
                    entries[i++] = old.entries[pos++];
                }
            } else {
                entries[i++] = items.size;
                for (const item of items) {
                    entries[i++] = files.get(item.file)!;
                    entries[i++] = item.ordinal;
                }
            }
        }
        if (i !== entries.length) throw Error("Inconsistent code index");
        return {offsets, entries};
    }
}

// Counts delimit each file's definitions and references in the two tables.
// Keep mtimeMs as a double for filesystems with sub-millisecond timestamps.
type FileRow = [path: string, lang: LanguageId, mtimeMs: number, ctimeMs: number, size: number, definitions: number, references: number];

interface Snapshot {
    version: string;
    root: string;
    skipped: ScanEntry[];
    files: FileRow[];
    strings: string[];
    // name ID, kind, start, end, owner ID, signature ID, word count
    symbols: Uint32Array;
    // name ID, kind, line, one-based local caller (zero for top level)
    refs: Uint32Array;
    names: Postings;
    words: Postings;
    references: Postings;
}

const HEADER = "LCG3";
const HEADER_SIZE = 12;

export function isSnapshot(bytes: Buffer): boolean {
    return bytes.length >= HEADER_SIZE && bytes.toString("latin1", 0, 4) === HEADER;
}

export function readSnapshot(bytes: Buffer): Snapshot {
    const data = bytes.subarray(HEADER_SIZE);
    if (!isSnapshot(bytes) || bytes.readBigUInt64LE(4) !== Bun.hash.xxHash64(data)) {
        throw Error("Invalid code index snapshot");
    }
    return deserialize(data) as Snapshot;
}

export function writeSnapshot(version: string, index: CodeIndex, skipped: ScanEntry[]): Buffer {
    const ids = new Map<CodeFile, number>();
    const rows: FileRow[] = [];
    let references = 0;
    for (const file of index.files.values()) {
        ids.set(file, ids.size);
        const defs = file instanceof SavedFile ? file.definitions : file.symbols.length;
        const count = file instanceof SavedFile ? file.references : file.refs.length;
        rows.push([file.path, file.lang, file.mtimeMs, file.ctimeMs, file.size, defs, count]);
        references += count;
    }
    const symbols = new Uint32Array(7 * index.symbolCount);
    const refs = new Uint32Array(4 * references);
    const strings: string[] = [];
    const dictionary = new Map<string, number>();
    function id(text: string): number {
        const known = dictionary.get(text);
        if (known !== undefined) return known;
        const key = strings.push(text) - 1;
        dictionary.set(text, key);
        return key;
    }
    let s = 0, r = 0, words = 0;
    for (const file of index.files.values()) {
        // Watcher edits replace whole files. Unchanged rows only need their
        // strings remapped when compacting the dictionary for the next save.
        if (file instanceof SavedFile) {
            const old = file.table;
            for (let n = 0, i = file.first; n < file.definitions; n++, i += 7) {
                symbols[s++] = id(old.strings[old.symbols[i]]);
                symbols[s++] = old.symbols[i + 1];
                symbols[s++] = old.symbols[i + 2];
                symbols[s++] = old.symbols[i + 3];
                symbols[s++] = id(old.strings[old.symbols[i + 4]]);
                symbols[s++] = id(old.strings[old.symbols[i + 5]]);
                symbols[s++] = old.symbols[i + 6];
                words += old.symbols[i + 6];
            }
            for (let n = 0, i = file.startRef; n < file.references; n++, i += 4) {
                refs[r++] = id(old.strings[old.refs[i]]);
                refs[r++] = old.refs[i + 1];
                refs[r++] = old.refs[i + 2];
                refs[r++] = old.refs[i + 3];
            }
            continue;
        }
        for (const symbol of file.symbols) {
            symbols[s++] = id(symbol.name);
            symbols[s++] = SYMBOL_KINDS.indexOf(symbol.kind);
            symbols[s++] = symbol.start;
            symbols[s++] = symbol.end;
            symbols[s++] = id(symbol.owner);
            symbols[s++] = id(symbol.signature);
            symbols[s++] = symbol.wordCount;
            words += symbol.wordCount;
        }
        for (const ref of file.refs) {
            refs[r++] = id(ref.name);
            refs[r++] = REF_KINDS.indexOf(ref.kind);
            refs[r++] = ref.line;
            refs[r++] = ref.from ? ref.from.ordinal + 1 : 0;
        }
    }
    const data = serialize({
        version, root: index.root, skipped, files: rows, strings, symbols, refs,
        names: index.defsByName.pack(ids, index.symbolCount),
        words: index.defsByWord.pack(ids, words),
        references: index.refsByName.pack(ids, references),
    } satisfies Snapshot);
    const header = Buffer.allocUnsafe(HEADER_SIZE);
    header.write(HEADER);
    header.writeBigUInt64LE(Bun.hash.xxHash64(data), 4);
    return Buffer.concat([header, data]);
}

// The search tables and caller links are already present. Materialize the
// JS objects once per accessed file so all queries share the same identities.
type Tables = Pick<Snapshot, "strings" | "symbols" | "refs">;

class SavedFile implements CodeFile {
    readonly path: string;
    readonly lang: LanguageId;
    readonly mtimeMs: number;
    readonly ctimeMs: number;
    readonly size: number;
    readonly definitions: number;
    readonly references: number;
    readonly first: number;
    readonly startRef: number;
    readonly index: CodeIndex;
    readonly table: Tables;
    private defs?: CodeSymbol[];
    private edges?: CodeRef[];

    constructor(index: CodeIndex, table: Tables, row: FileRow, first: number, startRef: number) {
        this.index = index;
        this.table = table;
        this.first = first;
        this.startRef = startRef;
        [this.path, this.lang, this.mtimeMs, this.ctimeMs, this.size, this.definitions, this.references] = row;
    }

    get symbols(): CodeSymbol[] {
        if (!this.defs) this.unpack();
        return this.defs!;
    }

    get refs(): CodeRef[] {
        if (!this.edges) this.unpack();
        return this.edges!;
    }

    private unpack(): void {
        const {strings, symbols, refs} = this.table;
        const defs = new Array<CodeSymbol>(this.definitions);
        const edges = new Array<CodeRef>(this.references);
        for (let i = 0, pos = this.first; i < defs.length; i++, pos += 7) {
            defs[i] = {
                name: strings[symbols[pos]], kind: SYMBOL_KINDS[symbols[pos + 1]],
                start: symbols[pos + 2], end: symbols[pos + 3], owner: strings[symbols[pos + 4]],
                signature: strings[symbols[pos + 5]], wordCount: symbols[pos + 6], ordinal: i, file: this, calls: [],
            };
        }
        for (let i = 0, pos = this.startRef; i < edges.length; i++, pos += 4) {
            const from = refs[pos + 3] ? defs[refs[pos + 3] - 1] : null;
            const ref: CodeRef = {
                name: strings[refs[pos]], kind: REF_KINDS[refs[pos + 1]], line: refs[pos + 2], from, ordinal: i, file: this,
            };
            edges[i] = ref;
            from?.calls.push(ref);
        }
        this.defs = defs;
        this.edges = edges;
    }
}

export function restoreSnapshot(index: CodeIndex, data: Snapshot): void {
    const {strings, symbols, refs} = data;
    const table = {strings, symbols, refs};
    let s = 0, r = 0;
    const files: CodeFile[] = [];
    for (const row of data.files) {
        const file = new SavedFile(index, table, row, s, r);
        s += file.definitions * 7;
        r += file.references * 4;
        index.symbolCount += file.definitions;
        index.files.set(file.path, file);
        files.push(file);
    }
    if (s !== symbols.length || r !== refs.length) throw Error("Invalid snapshot counts");
    const symbol = (file: CodeFile, ordinal: number) => file.symbols[ordinal];
    index.defsByName.restore(data.names, files, symbol);
    index.defsByWord.restore(data.words, files, symbol);
    index.refsByName.restore(data.references, files, (file, ordinal) => file.refs[ordinal]);
}
