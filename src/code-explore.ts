import { truncateToTokenBudget } from "./token-counter.js";
import { readFileSync } from "node:fs";
import { basename, join, posix } from "node:path";
import { splitWords, type CodeFile, type CodeIndex, type CodeRef, type CodeSymbol } from "./code-index.js";
import { CONTAINER_KINDS } from "./code-languages.js";

export interface ExploreOptions {
    mode?: "source" | "lookup" | "callers" | "edit";
    contains?: string;
    scope?: string;
    maxFiles: number;
    tokenBudget: number;
}

export interface ExploreSymbol {
    name: string;
    kind: string;
    file: string;
    startLine: number;
    endLine: number;
}

export interface ExploreResult {
    text: string;
    symbols: ExploreSymbol[];
    indexedFiles: number;
    indexedSymbols: number;
}

interface QueryTerms {
    names: Array<{ name: string; owner: string }>;
    words: string[];
    files: string[];
}

interface Range {
    start: number;
    end: number;
}

interface FileView {
    file: CodeFile;
    lines: string[];
    ranges: Range[];
    labels: string[];
}

const STOP_WORDS = new Set([
    "a", "an", "and", "are", "about", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "i", "if", "in", "into",
    "is", "it", "its", "me", "of", "on", "or", "show", "that", "the", "this", "to", "what", "when", "where", "which", "who",
    "why", "with", "work", "works", "working", "explain", "find", "get", "code", "function", "functions", "method", "methods",
    "class", "classes", "file", "files", "call", "calls", "called", "caller", "callers", "flow", "implementation", "implemented",
    "used", "uses", "using", "between", "through", "should", "would", "could", "there", "their", "they", "them", "we", "our",
]);

const IDENTIFIER = /[A-Za-z_$][\w$]*(?:(?:\.|::|#|->)[A-Za-z_$][\w$]*)*/g;
const FILE_TOKEN = /[\w@.\\/-]*\.[A-Za-z][A-Za-z0-9+]{0,5}(?![\w(])/g;
const CONTAINER_OUTLINE_LINES = 80;
const MAX_SYMBOL_LINES = 160;
const MAX_LINE_CHARS = 320;
const MAX_CANDIDATES = 60;
const MAX_WORD_FANOUT = 5_000;
const PATH_SEARCH_DEPTH = 4;
const PATH_SEARCH_VISITS = 4_000;
const IMPACT_DEPTH = 3;
const IMPACT_VISITS = 3_000;
const LIST_LIMIT = 8;

function parseQuery(query: string): QueryTerms {
    const files = [...query.matchAll(FILE_TOKEN)]
        .map((match) => match[0].replace(/\\/g, "/").replace(/^\.\//, "").toLowerCase())
        .filter((token) => token.length > 2 && !/^\.?\d/.test(token));
    const names: QueryTerms["names"] = [];
    const words = new Set<string>();
    for (const match of query.matchAll(IDENTIFIER)) {
        const parts = match[0].split(/\.|::|#|->/);
        for (let i = 0; i < parts.length; i++) {
            const name = parts[i];
            if (name === name.toLowerCase() && STOP_WORDS.has(name)) continue;
            names.push({ name, owner: i > 0 ? parts[i - 1] : "" });
            for (const word of splitWords(name)) if (!STOP_WORDS.has(word)) words.add(word);
        }
    }
    return { names, words: [...words], files };
}

export function qualified(symbol: CodeSymbol): string {
    return symbol.owner ? `${symbol.owner}.${symbol.name}` : symbol.name;
}

function directoryOf(path: string): string {
    return posix.dirname(path);
}

export function resolveRef(ref: CodeRef): CodeSymbol[] {
    const defs = ref.file.index.defsByName.get(ref.name);
    if (!defs) return [];
    if (defs.size === 1) return [...defs];
    const sameFile: CodeSymbol[] = [];
    const sameDirectory: CodeSymbol[] = [];
    const directory = directoryOf(ref.file.path);
    for (const def of defs) {
        if (def.file === ref.file) sameFile.push(def);
        else if (directoryOf(def.file.path) === directory) sameDirectory.push(def);
    }
    if (sameFile.length > 0) return sameFile;
    if (sameDirectory.length > 0) return sameDirectory;
    return defs.size <= 3 ? [...defs] : [];
}

export function referencesTo(symbol: CodeSymbol): CodeRef[] {
    const refs = symbol.file.index.refsByName.get(symbol.name);
    if (!refs) return [];
    const result: CodeRef[] = [];
    for (const ref of refs) if (ref.from !== symbol && resolveRef(ref).includes(symbol)) result.push(ref);
    return result.sort((a, b) => Number(b.kind === "call") - Number(a.kind === "call"));
}

function callees(symbol: CodeSymbol): Array<{ ref: CodeRef; target: CodeSymbol }> {
    const result: Array<{ ref: CodeRef; target: CodeSymbol }> = [];
    const seen = new Set<CodeSymbol>([symbol]);
    for (const ref of symbol.calls) {
        if (ref.kind !== "call" && ref.kind !== "inherit") continue;
        for (const target of resolveRef(ref)) {
            if (seen.has(target)) continue;
            seen.add(target);
            result.push({ ref, target });
        }
    }
    return result;
}

const fileTerms = new WeakMap<CodeFile, string[]>();

function pathWords(file: CodeFile): string[] {
    let words = fileTerms.get(file);
    if (!words) {
        words = splitWords(file.path.replace(/\.[^./]+$/, ""));
        fileTerms.set(file, words);
    }
    return words;
}

function score(indexes: readonly CodeIndex[], terms: QueryTerms): Map<CodeSymbol, number> {
    const scores = new Map<CodeSymbol, number>();
    const add = (symbol: CodeSymbol, value: number): void => {
        scores.set(symbol, (scores.get(symbol) ?? 0) + value);
    };

    for (const index of indexes) {
        const total = Math.max(index.symbolCount, 1);
        for (const { name, owner } of terms.names) {
            const exact = index.defsByName.get(name);
            if (exact) {
                for (const symbol of exact) add(symbol, 10 + (owner && symbol.owner === owner ? 8 : 0) + (CONTAINER_KINDS.has(symbol.kind) ? 1 : 0));
            }
            const lower = name.toLowerCase();
            const folded = index.defsByWord.get(lower);
            if (folded) {
                for (const symbol of folded) if (symbol.name !== name && symbol.name.toLowerCase() === lower) add(symbol, 7);
            }
        }

        for (const word of terms.words) {
            const matches = index.defsByWord.get(word);
            if (matches && matches.size <= MAX_WORD_FANOUT) {
                const idf = Math.log(1 + total / matches.size);
                for (const symbol of matches) add(symbol, idf / Math.sqrt(symbol.wordCount));
            }
            if (word.length < 4) continue;
            for (const vocabulary of index.defsByWord.keys()) {
                if (vocabulary === word || !vocabulary.startsWith(word)) continue;
                const symbols = index.defsByWord.get(vocabulary)!;
                if (symbols.size > MAX_WORD_FANOUT) continue;
                const idf = Math.log(1 + total / symbols.size) * 0.4;
                for (const symbol of symbols) add(symbol, idf / Math.sqrt(symbol.wordCount));
            }
        }

        for (const token of terms.files) {
            for (const file of index.files.values()) {
                const path = file.path.toLowerCase();
                if (path !== token && !path.endsWith(`/${token}`)) continue;
                for (const symbol of file.symbols) if (!symbol.owner) add(symbol, 6);
            }
        }
    }

    if (terms.words.length > 0) {
        for (const [symbol, value] of scores) {
            let hits = 0;
            const parts = pathWords(symbol.file);
            for (const word of terms.words) if (parts.includes(word)) hits++;
            const kindWeight = symbol.kind === "constant" ? 0.6 : symbol.kind === "type" || symbol.kind === "impl" ? 0.85 : 1;
            scores.set(symbol, (value + hits * 0.75) * kindWeight);
        }
    }
    return scores;
}

function findPath(from: CodeSymbol, targets: ReadonlySet<CodeSymbol>): CodeSymbol[] | null {
    if (!targets.size) return null;
    const parents = new Map<CodeSymbol, CodeSymbol | null>([[from, null]]);
    let frontier = [from];
    for (let depth = 0; depth < PATH_SEARCH_DEPTH && frontier.length > 0 && parents.size < PATH_SEARCH_VISITS; depth++) {
        const next: CodeSymbol[] = [];
        for (const symbol of frontier) {
            for (const { target } of callees(symbol)) {
                if (parents.has(target)) continue;
                parents.set(target, symbol);
                if (targets.has(target)) {
                    const path = [target];
                    for (let step = parents.get(target); step; step = parents.get(step)) path.push(step);
                    return path.reverse();
                }
                next.push(target);
            }
        }
        frontier = next;
    }
    return null;
}

export function impactOf(symbol: CodeSymbol): { symbols: number; files: number } {
    const seen = new Set<CodeSymbol>([symbol]);
    const files = new Set<CodeFile>();
    let frontier = [symbol];
    for (let depth = 0; depth < IMPACT_DEPTH && frontier.length > 0 && seen.size < IMPACT_VISITS; depth++) {
        const next: CodeSymbol[] = [];
        for (const current of frontier) {
            for (const ref of referencesTo(current)) {
                files.add(ref.file);
                if (ref.from && !seen.has(ref.from)) {
                    seen.add(ref.from);
                    next.push(ref.from);
                }
            }
        }
        frontier = next;
    }
    return { symbols: seen.size - 1, files: files.size };
}

function rangeFor(symbol: CodeSymbol): { range: Range; outline: number[] } {
    const length = symbol.end - symbol.start + 1;
    if (CONTAINER_KINDS.has(symbol.kind) && length > CONTAINER_OUTLINE_LINES) {
        const members = symbol.file.symbols
            .filter((member) => member !== symbol && member.start > symbol.start && member.end <= symbol.end && member.owner === symbol.name)
            .map((member) => member.start);
        if (members.length > 0) {
            const headerEnd = Math.min(members[0] - 1, symbol.start + 11);
            return { range: { start: symbol.start, end: Math.max(symbol.start, headerEnd) }, outline: [...members, symbol.end] };
        }
    }
    if (length > MAX_SYMBOL_LINES) return { range: { start: symbol.start, end: symbol.start + MAX_SYMBOL_LINES - 1 }, outline: [] };
    return { range: { start: symbol.start, end: symbol.end }, outline: [] };
}

function covered(ranges: readonly Range[], start: number, end: number): boolean {
    return ranges.some((range) => range.start <= start && range.end >= end);
}

function cost(lines: readonly string[], ranges: readonly Range[], range: Range): number {
    let chars = 0;
    for (let line = range.start; line <= range.end && line <= lines.length; line++) {
        if (!covered(ranges, line, line)) chars += Math.min(lines[line - 1].length, MAX_LINE_CHARS) + 8;
    }
    return chars;
}

function mergeRanges(ranges: readonly Range[]): Range[] {
    const sorted = [...ranges].sort((a, b) => a.start - b.start);
    const merged: Range[] = [];
    for (const range of sorted) {
        const last = merged[merged.length - 1];
        if (last && range.start <= last.end + 2) last.end = Math.max(last.end, range.end);
        else merged.push({ ...range });
    }
    return merged;
}

function renderLines(lines: readonly string[], ranges: readonly Range[]): string {
    const out: string[] = [];
    for (const range of mergeRanges(ranges)) {
        if (out.length > 0) out.push("⋮");
        for (let line = range.start; line <= Math.min(range.end, lines.length); line++) {
            const text = lines[line - 1];
            out.push(`${line}\t${text.length > MAX_LINE_CHARS ? `${text.slice(0, MAX_LINE_CHARS)}…` : text}`);
        }
    }
    return out.join("\n");
}

function readLines(file: CodeFile): string[] | null {
    try {
        return readFileSync(join(file.index.root, file.path), "utf8").split(/\r?\n/);
    } catch {
        return null;
    }
}

function suggestions(indexes: readonly CodeIndex[], terms: QueryTerms): string[] {
    const found = new Set<string>();
    for (const index of indexes) {
        for (const word of terms.words) {
            if (word.length < 3) continue;
            for (const vocabulary of index.defsByWord.keys()) {
                if (!vocabulary.includes(word)) continue;
                for (const symbol of index.defsByWord.get(vocabulary)!) {
                    found.add(symbol.name);
                    if (found.size >= 12) return [...found];
                }
            }
        }
    }
    return [...found];
}

// A UTF-8 byte is an upper bound of one cl100k token. Most compact
// responses need neither a tokenizer initialization nor a file read.
export function bounded(text: string, budget: number): string {
    if (Buffer.byteLength(text) <= budget) return text;
    const clipped = truncateToTokenBudget(text, budget);
    if (clipped.text === text) return text;
    return truncateToTokenBudget(text, budget - 10).text + "\n… truncated";
}

// Parsing order varies between workers. Keep token and workspace order, then
// put concrete implementations ahead of declarations within each result set.
function compareDefinitions(a: CodeSymbol, b: CodeSymbol): number {
    const x = a.file.path, y = b.file.path;
    if (x === y) return a.start - b.start || a.end - b.end;
    const declaration = /\.d\.[cm]?ts$/i;
    return Number(declaration.test(x)) - Number(declaration.test(y)) || (x < y ? -1 : 1);
}

export function exactMatches(indexes: readonly CodeIndex[], query: string): CodeSymbol[] | undefined {
    if (indexes.length === 1 && !/[\s,.#]|::|->/.test(query)) {
        const defs = indexes[0].defsByName.get(query);
        if (!defs) return;
        return defs.size === 1 ? [...defs] : [...defs].sort(compareDefinitions);
    }
    const names = query.trim().split(/[\s,]+/);
    const matches = new Set<CodeSymbol>();
    for (const token of names) {
        const parts = token.split(/\.|::|#|->/);
        const name = parts.pop()!;
        const owner = parts.at(-1);
        let found = false;
        for (const index of indexes) {
            const defs = index.defsByName.get(name);
            if (!defs) continue;
            const local = [...defs].filter(symbol => !owner || owner === symbol.owner);
            if (local.length) found = true;
            for (const symbol of local.sort(compareDefinitions)) matches.add(symbol);
        }
        if (!found) return;
    }
    return [...matches];
}

// An edit is an exact query. A typo in one requested name must not expand the
// rest of a batch into a fuzzy graph search. Resolve every name independently.
function editView(indexes: readonly CodeIndex[], query: string, options: ExploreOptions,
    display: (file: CodeFile) => string): Pick<ExploreResult, "text" | "symbols"> {
    const requested = [...new Set(query.trim().split(/[\s,]+/).filter(Boolean))];
    if (requested.length > MAX_CANDIDATES) throw Error("Batch at most 60 names per edit query.");
    const scope = options.scope?.replaceAll("\\", "/").replace(/^\.\//, "").replace(/\/+$/, "");
    const files = new Map<CodeFile, string[] | null>();
    const symbols: ExploreSymbol[] = [];
    const output: string[] = [];
    const seen = new Set<CodeSymbol>();
    let bytes = 0;
    let omitted = 0;
    for (const token of requested) {
        const matches = (exactMatches(indexes, token) ?? []).filter(({file}) =>
            !scope || file.path === scope || file.path.startsWith(scope + "/"));
        if (!matches.length) output.push(token + " (not found)");
        for (const symbol of matches) {
            if (seen.has(symbol)) continue;
            seen.add(symbol);
            const {file, start, end} = symbol;
            if (symbols.length >= MAX_CANDIDATES || (!files.has(file) && files.size >= options.maxFiles)) {
                omitted++;
                continue;
            }
            if (!files.has(file)) files.set(file, readLines(file));
            const lines = files.get(file);
            const path = display(file);
            if (!lines || lines.length < end) {
                output.push(path + " (unavailable, retry after refresh)");
                continue;
            }
            const name = qualified(symbol);
            const selected: string[] = [];
            for (let n=start; n<=end; n++) {
                const line = lines[n-1];
                if (options.contains && !line.includes(options.contains)) continue;
                if (selected.length >= MAX_SYMBOL_LINES || bytes > options.tokenBudget * 12) {
                    selected.push("… truncated");
                    break;
                }
                const row = n + " " + line;
                selected.push(row);
                bytes += Buffer.byteLength(row);
            }
            if (!selected.length) continue;
            output.push(name + " " + path + "\n" + selected.join("\n"));
            symbols.push({name,kind:symbol.kind,file:path,startLine:start,endLine:end});
        }
    }
    if (omitted) output.push("+" + omitted + " matches omitted");
    if (options.contains && !symbols.length) output.push("No lines matched the literal filter.");
    return {text: bounded(output.join("\n"), options.tokenBudget), symbols};
}

export function explore(indexes: readonly CodeIndex[], query: string, options: ExploreOptions): ExploreResult {
    const indexedFiles = indexes.reduce((sum, index) => sum + index.files.size, 0);
    const indexedSymbols = indexes.reduce((sum, index) => sum + index.symbolCount, 0);
    const display = (file: CodeFile): string => (indexes.length > 1 ? `${basename(file.index.root)}/${file.path}` : file.path);
    const location = (file: CodeFile, line: number): string => `${display(file)}:${line}`;
    const header = `${indexedFiles} files, ${indexedSymbols} symbols indexed${indexes.length > 1 ? ` across ${indexes.length} roots` : ""}.`;

    if (options.mode === "edit") {
        return {...editView(indexes, query, options, display), indexedFiles, indexedSymbols};
    }
    if (options.contains || options.scope) throw Error("'contains' and 'scope' require mode 'edit'.");
    const exact = exactMatches(indexes, query);
    let seeds: CodeSymbol[];
    let matchCount: number;
    if (exact) {
        // Exact hits already have stable ordering and equal weight. Avoid the
        // fuzzy tokenizer, scoring map and a second sort on this common path.
        seeds = exact.slice(0, MAX_CANDIDATES);
        matchCount = exact.length;
    } else {
        const terms = parseQuery(query);
        const ranked = [...score(indexes, terms)].sort((a, b) => b[1] - a[1]);
        if (ranked.length === 0) {
            const similar = suggestions(indexes, terms);
            const text = [header, `No symbols match "${query}".`, similar.length > 0 ? `Similar names: ${similar.join(", ")}` : ""]
                .filter(Boolean).join("\n");
            return { text: bounded(text, options.tokenBudget), symbols: [], indexedFiles, indexedSymbols };
        }
        const cutoff = ranked[0][1] * 0.2;
        seeds = ranked.slice(0, MAX_CANDIDATES).filter(([, value]) => value >= cutoff).map(([symbol]) => symbol);
        matchCount = ranked.length;
    }

    if (options.mode === "lookup" || options.mode === "callers") {
        const lines: string[] = [];
        const files = new Set<CodeFile>();
        const symbols: ExploreSymbol[] = [];
        for (const symbol of seeds) {
            if (!files.has(symbol.file) && files.size >= options.maxFiles) continue;
            files.add(symbol.file);
            const name = qualified(symbol);
            const file = display(symbol.file);
            symbols.push({ name, kind: symbol.kind, file, startLine: symbol.start, endLine: symbol.end });
            lines.push(`${name} ${file}:${symbol.start}-${symbol.end}`);
            if (options.mode === "callers") {
                const calls = referencesTo(symbol).filter(ref => ref.kind === "call");
                for (const ref of calls.slice(0, 40)) {
                    lines.push(`← ${ref.from ? qualified(ref.from) : "(top level)"} ${location(ref.file, ref.line)}`);
                }
                if (calls.length > 40) lines.push(`+${calls.length - 40} calls`);
            }
        }
        const omitted = matchCount - symbols.length;
        if (omitted) lines.push(`+${omitted} other matches`);
        return { text: bounded(lines.join("\n"), options.tokenBudget), symbols, indexedFiles, indexedSymbols };
    }

    const seedSet = new Set(seeds);
    const paths: CodeSymbol[][] = [];
    const bridges: CodeSymbol[] = [];
    for (const seed of seeds.slice(0, 6)) {
        const path = findPath(seed, new Set([...seedSet].filter((other) => other !== seed)));
        if (!path || paths.some((existing) => existing.length === path.length && existing.every((step, i) => step === path[i]))) continue;
        paths.push(path);
        for (const step of path.slice(1, -1)) if (!seedSet.has(step) && !bridges.includes(step)) bridges.push(step);
    }

    const budget = options.tokenBudget * 4 * 0.8;
    let spent = 0;
    const views = new Map<CodeFile, FileView>();
    const shown: CodeSymbol[] = [];
    const more: CodeSymbol[] = [];

    for (const symbol of [...seeds, ...bridges]) {
        let view = views.get(symbol.file);
        if (!view) {
            if (views.size >= options.maxFiles) {
                more.push(symbol);
                continue;
            }
            const lines = readLines(symbol.file);
            if (!lines) continue;
            view = { file: symbol.file, lines, ranges: [], labels: [] };
        }
        if (covered(view.ranges, symbol.start, symbol.end)) {
            shown.push(symbol);
            continue;
        }
        const { range, outline } = rangeFor(symbol);
        const extra = cost(view.lines, view.ranges, range) + outline.reduce((sum, line) => sum + cost(view.lines, view.ranges, { start: line, end: line }), 0);
        if (spent + extra > budget && shown.length > 0) {
            more.push(symbol);
            continue;
        }
        spent += extra;
        view.ranges.push(range, ...outline.map((line) => ({ start: line, end: line })));
        const truncated = range.end < symbol.end && outline.length === 0 ? ", truncated" : outline.length > 0 ? ", outline" : "";
        view.labels.push(`${symbol.kind} ${qualified(symbol)} L${symbol.start}-${symbol.end}${truncated}`);
        views.set(symbol.file, view);
        shown.push(symbol);
    }

    const sections: string[] = [header];
    for (const view of views.values()) {
        sections.push(`## ${display(view.file)}\n${view.labels.join(" · ")}\n${renderLines(view.lines, view.ranges)}`);
    }

    if (paths.length > 0) {
        sections.push(`## Call paths\n${paths.map((path) => path.map(qualified).join(" → ")).join("\n")}`);
    }

    const relations: string[] = [];
    for (const symbol of shown.slice(0, 6)) {
        const refs = referencesTo(symbol);
        if (refs.length > 0) {
            const listed = refs.slice(0, LIST_LIMIT).map((ref) => `${ref.from ? qualified(ref.from) : "(top level)"} ${location(ref.file, ref.line)}`);
            relations.push(`${qualified(symbol)} ← ${listed.join(", ")}${refs.length > LIST_LIMIT ? ` +${refs.length - LIST_LIMIT} more` : ""}`);
        }
        const targets = callees(symbol);
        if (targets.length > 0) {
            const listed = targets.slice(0, LIST_LIMIT).map(({ target }) => `${qualified(target)} ${location(target.file, target.start)}`);
            relations.push(`${qualified(symbol)} → ${listed.join(", ")}${targets.length > LIST_LIMIT ? ` +${targets.length - LIST_LIMIT} more` : ""}`);
        }
    }
    if (relations.length > 0) sections.push(`## References and calls\n${relations.join("\n")}`);

    const impact = shown.length > 0 ? impactOf(shown[0]) : { symbols: 0, files: 0 };
    if (impact.symbols > 0) {
        sections.push(`## Impact\n${impact.symbols} symbols in ${impact.files} files reach ${qualified(shown[0])} within ${IMPACT_DEPTH} hops.`);
    }

    if (more.length > 0) {
        sections.push(`## More matches\n${more.slice(0, 15).map((symbol) => `${symbol.kind} ${qualified(symbol)} ${location(symbol.file, symbol.start)}`).join("\n")}`);
    }

    return {
        text: bounded(sections.join("\n\n"), options.tokenBudget),
        symbols: shown.map((symbol) => ({
            name: qualified(symbol),
            kind: symbol.kind,
            file: display(symbol.file),
            startLine: symbol.start,
            endLine: symbol.end,
        })),
        indexedFiles,
        indexedSymbols,
    };
}
