import { dlopen, suffix, type Pointer } from "bun:ffi";
import { join } from "node:path";
import type { LanguageId, RefKind } from "./code-languages.js";
import { installRuntime } from "./native.js";
import { parserAsset, parserKey } from "./parser-asset.js";

let path: string | null | undefined;
export function parserPath(): string | null {
    if (path !== undefined) return path;
    if (!parserAsset || process.env.LATENTCONTEXT_WASM_ONLY === "1") return null;
    try {
        const name = "latent-parser." + suffix;
        return path = join(installRuntime([[name, parserAsset]], parserKey), name);
    } catch {
        // A read-only home or a restricted environment still supports WASM.
        return path = null;
    }
}

function load(file: string) {
    return dlopen(file, {
        lc_open: {args: ["buffer", "buffer", "u32"], returns: "ptr"},
        lc_close: {args: ["ptr"], returns: "void"},
        lc_parse: {args: ["ptr", "buffer", "u32", "u32", "buffer", "u32"], returns: "u32"},
    });
}

type Library = ReturnType<typeof load>;
let library: Library | null | undefined;

export function nativeLoaded(): boolean {
    return !!library;
}

export function nativeBatch(file: string | null) {
    if (!file) return;
    if (library === undefined) {
        try {
            library = load(file);
        } catch {
            library = null;
        }
    }
    if (library) return new ParserBatch(library);
}

export interface Capture {
    name: string;
    startIndex: number;
    endIndex: number;
    startRow: number;
    endRow: number;
}

type Handle = {ptr: Pointer | bigint; names: string[]; refs: (RefKind | undefined)[]};
type ReferenceSink = (kind: RefKind, start: number, end: number, row: number) => void;

// Each capture is encoded in five u32s. The low bit in the first word marks
// the last capture of a match. Consume synchronously before reusing the buffer.
function* matches(words: Uint32Array, length: number, handle: Handle, reference?: ReferenceSink): Iterable<Capture[]> {
    let group: Capture[] = [];
    for (let i = 1; i < length; i += 5) {
        const capture = words[i] >>> 1;
        const kind = handle.refs[capture];
        // Most matches contain a single reference. Consume those offsets in
        // place instead of allocating a capture and a one-element array.
        if (kind && reference && (words[i] & 1) && !group.length) {
            reference(kind, words[i+1], words[i+2], words[i+3]);
            continue;
        }
        group.push({
            name: handle.names[capture],
            startIndex: words[i+1], endIndex: words[i+2],
            startRow: words[i+3], endRow: words[i+4],
        });
        if (words[i] & 1) {
            yield group;
            group = [];
        }
    }
}

class ParserBatch {
    private handles = new Map<LanguageId, Handle | null>();
    private api: Library["symbols"];
    private out = new Uint32Array(16_384);

    constructor(lib: Library) {
        this.api = lib.symbols;
    }

    private open(lang: LanguageId): Handle | null {
        const names = Buffer.alloc(1024);
        const ptr = this.api.lc_open(Buffer.from(lang + "\0"), names, names.length);
        if (!ptr) return null;
        // The table ends in a double NUL. Decode only the populated names.
        const table = names.toString("utf8", 0, names.indexOf("\0\0")).split("\0");
        const refs = table.map(name => name.startsWith("ref.") ? name.slice(4) as RefKind : undefined);
        return {ptr, names: table, refs};
    }

    parse(lang: LanguageId, source: string, partial: boolean, reference?: ReferenceSink) {
        if (!this.handles.has(lang)) this.handles.set(lang, this.open(lang));
        const handle = this.handles.get(lang);
        if (!handle || !source.length) return;
        // Match the web binding even for ASCII. Tree-sitter's error recovery
        // uses byte distances, so switching encoding changes incomplete trees.
        const text = Buffer.from(source, "utf16le");
        const read = () => this.api.lc_parse(handle.ptr, text, text.length, Number(partial), this.out, this.out.length);
        let used = read();
        if (used > this.out.length && used <= 4_000_000) {
            this.out = new Uint32Array(used);
            used = read();
        }
        if (!used || used > this.out.length) return;
        return {valid: !!this.out[0], matches: matches(this.out, used, handle, reference)};
    }

    close() {
        for (const handle of this.handles.values()) if (handle) this.api.lc_close(handle.ptr);
        this.handles.clear();
    }
}

export type NativeBatch = ReturnType<typeof nativeBatch>;
