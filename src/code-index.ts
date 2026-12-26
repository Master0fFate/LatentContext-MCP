import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, lstatSync, renameSync, unlinkSync, watch, writeFileSync, type FSWatcher } from "node:fs";
import { writeFile } from "node:fs/promises";
import manifest from "../package.json" with { type: "json" };
import { dirname, join, sep } from "node:path";
import { Lookup, readSnapshot, restoreSnapshot, writeSnapshot } from "./code-cache.js";
import { extensionConfig, REF_KINDS, SYMBOL_KINDS, type LanguageId, type RefKind, type SymbolKind } from "./code-languages.js";
import type { RefTuple, SymbolTuple } from "./code-parser.js";
import { parseInWorkers, parserForIndex, prepareParser, priorityPaths, scanInWorker, type PriorityFiles } from "./code-pool.js";
import { IGNORED_DIRS, isPathIgnored, MAX_FILE_BYTES, scanTree, validProjectPath, type ScanEntry } from "./code-scan.js";
import { parseFiles, type IndexedSource, type ParseItem } from "./code-worker.js";
import { log } from "./logger.js";

export interface CodeSymbol {
    name: string;
    kind: SymbolKind;
    start: number;
    end: number;
    owner: string;
    signature: string;
    wordCount: number;
    ordinal: number;
    file: CodeFile;
    calls: CodeRef[];
}

export interface CodeRef {
    name: string;
    kind: RefKind;
    line: number;
    from: CodeSymbol | null;
    ordinal: number;
    file: CodeFile;
}

export interface CodeFile extends ScanEntry {
    lang: LanguageId;
    symbols: CodeSymbol[];
    refs: CodeRef[];
    index: CodeIndex;
}

const CACHE_VERSION = manifest.version + ":detect1:" + extensionConfig;
const MAX_FILES = 200_000;
const INLINE_PARSE_LIMIT = 128;
const PRIORITY_THRESHOLD = 512;
const MAX_DIRTY = 4_000;
const MAX_LINUX_WATCHED_DIRS = 8_000;
const SAVE_DELAY_MS = 1_500;
const RECURSIVE_WATCH = process.platform === "win32" || process.platform === "darwin";

export function splitWords(identifier: string): string[] {
    if (/^[a-z0-9]+$/.test(identifier)) return [identifier];
    const whole = identifier.toLowerCase();
    const separated = whole === identifier ? whole : identifier
        .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
        .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
        .toLowerCase();
    const words = separated.split(/[^a-z0-9]+/).filter((word) => word.length > 1);
    if (!words.includes(whole)) words.push(whole);
    return [...new Set(words)];
}

function addTo<T extends CodeSymbol | CodeRef>(map: Lookup<T>, key: string, value: T): void {
    const set = map.get(key);
    if (set) set.add(value);
    else map.set(key, new Set<T>().add(value));
}

function removeFrom<T extends CodeSymbol | CodeRef>(map: Lookup<T>, key: string, value: T): void {
    const set = map.get(key);
    if (set && set.delete(value) && set.size === 0) map.delete(key);
}

function toRelative(path: string): string {
    return sep === "/" ? path : path.split(sep).join("/");
}

export class CodeIndex {
    readonly files = new Map<string, CodeFile>();
    readonly defsByName = new Lookup<CodeSymbol>();
    readonly defsByWord = new Lookup<CodeSymbol>();
    readonly refsByName = new Lookup<CodeRef>();
    symbolCount = 0;

    // Cache metadata only for non-code, including files with no usable grammar.
    private readonly skipped = new Map<string, ScanEntry>();
    private readonly cachePath: string;
    private readonly dirty = new Set<string>();
    private readonly dirWatchers = new Map<string, FSWatcher>();
    private rootWatcher: FSWatcher | null = null;
    private loaded = false;
    private scanning = false;
    private closed = false;
    private priority?: { names: string[]; done: Promise<void>; publish: () => void };
    private watching = false;
    private rescan = false;
    private unsaved = false;
    private pendingSave?: string;
    private refreshing: Promise<void> | null = null;
    private saveTimer: NodeJS.Timeout | null = null;

    readonly root: string;

    constructor(root: string, cacheDir: string) {
        this.root = root;
        this.cachePath = join(cacheDir, `${createHash("sha1").update(root).digest("hex").slice(0, 16)}.bin`);
    }

    // A one-shot edit slice has no references outside its scope. Keep it
    // separate from the persistent graph so it can never poison a snapshot.
    static async editSlice(root: string, scope: string, names: string[]): Promise<CodeIndex> {
        const slice = new CodeIndex(root, "");
        const {files} = await scanInWorker(root, MAX_FILES, {scope, names});
        await slice.parse(files);
        return slice;
    }

    // A caller can join a warmup already started by MCP initialization. Only
    // one exact batch gets priority. All other queries wait for the full graph.
    async readyFor(names: string[]): Promise<void> {
        const full = this.ready();
        if (this.scanning && !this.priority) {
            let publish!: () => void;
            const done = new Promise<void>(resolve => { publish = resolve; });
            this.priority = { names, done, publish };
        }
        const batch = this.priority;
        if (!batch || !names.every(name => batch.names.includes(name))) return full;
        await Promise.race([batch.done, full]);
        if (this.dirty.size || this.rescan) {
            await full;
            await this.ready();
        }
    }

    get current(): boolean {
        return this.watching && !this.refreshing && !this.rescan && this.dirty.size === 0;
    }

    get building(): boolean {
        return this.priority !== undefined;
    }

    ready(): Promise<void> {
        this.refreshing ??= this.refresh().catch(error => {
            this.rescan = true;
            throw error;
        }).finally(() => {
            this.priority = undefined;
            this.scanning = false;
            this.refreshing = null;
        });
        return this.refreshing;
    }

    close(): void {
        this.closed = true;
        this.stopWatching();
        if (this.saveTimer) clearTimeout(this.saveTimer);
        this.saveTimer = null;
        if (this.unsaved || this.pendingSave) void this.save(true);
    }

    private async refresh(): Promise<void> {
        if (!this.loaded || this.rescan || !this.watching) {
            await this.fullSync();
            return;
        }
        if (this.dirty.size > 0) await this.flushDirty();
    }

    private async fullSync(retry = false): Promise<void> {
        this.rescan = false;
        this.dirty.clear();
        const startedAt = performance.now();
        // The worker needs only the root path. Open the saved search tables
        // while it collects fresh metadata. Never answer from an unchecked cache.
        const scan = scanInWorker(this.root, MAX_FILES);
        if (!this.loaded) {
            this.loaded = true;
            this.loadCache();
            this.scanning = this.files.size === 0 && this.skipped.size === 0;
            if (this.scanning) prepareParser();
        }
        const { files, dirs } = await scan;
        this.scanning = false;
        if (this.closed) return;
        // A cold build has no prior paths to diff. On restart even skipped
        // files must be checked, since a non-code file can become source.
        let changed = files;
        let removed = 0;
        if (this.files.size || this.skipped.size) {
            const seen = new Set<string>();
            changed = [];
            for (const entry of files) {
                seen.add(entry.path);
                if (this.changed(entry)) changed.push(entry);
            }
            for (const previous of [this.files, this.skipped]) {
                for (const path of previous.keys()) {
                    if (!seen.has(path)) {
                        this.remove(path);
                        removed++;
                    }
                }
            }
        }
        // Watch during both priority builds and offline edit reconciliation.
        this.watch(dirs);
        const priority = this.priority;
        if (priority && changed.length >= PRIORITY_THRESHOLD) {
            const reuse = await priorityPaths(this.root, changed, priority.names);
            if (this.closed) return;
            // Reserve the first worker(s) for hits and keep the rest busy.
            const first = this.parse(changed.filter(f => reuse.first.has(f.path)), reuse).then(() => {
                if (this.watching && !this.closed) priority.publish();
            });
            const rest = this.parse(changed.filter(f => !reuse.first.has(f.path)), reuse, first);
            await Promise.all([first, rest]);
            this.priority = undefined;
        } else {
            await this.parse(changed);
        }
        if (this.closed) return;
        if (changed.length > 0 || removed > 0) this.scheduleSave();
        if (this.rescan && !retry) return this.fullSync(true);
        if (this.dirty.size) await this.flushDirty();
        if (files.length >= MAX_FILES) log("warning", `Code index for ${this.root} stopped at ${MAX_FILES} files`);
        log("info", `Code index ${this.root}: ${this.files.size} files, ${this.symbolCount} symbols, ${changed.length} parsed, ${removed} removed in ${Math.round(performance.now() - startedAt)}ms`);
    }

    private changed(entry: ScanEntry): boolean {
        const previous = this.files.get(entry.path) ?? this.skipped.get(entry.path);
        return !previous || previous.mtimeMs !== entry.mtimeMs || previous.ctimeMs !== entry.ctimeMs || previous.size !== entry.size;
    }

    private async flushDirty(): Promise<void> {
        const paths = [...this.dirty];
        this.dirty.clear();
        const changed: ScanEntry[] = [];
        let removed = 0;
        for (const path of paths) {
            const full = join(this.root, path);
            const stats = lstatSync(full, { throwIfNoEntry: false });
            if (!stats || stats.isSymbolicLink() || !validProjectPath(path) || isPathIgnored(this.root, path)) {
                removed += this.removeTree(path);
            } else if (stats.isDirectory()) {
                const { files, dirs } = scanTree(this.root, path);
                for (const entry of files) if (this.changed(entry)) changed.push(entry);
                if (!RECURSIVE_WATCH) this.watchDirs(dirs);
            } else if (stats.isFile()) {
                if (stats.size > MAX_FILE_BYTES) {
                    removed += this.removeTree(path);
                    continue;
                }
                changed.push({ path, mtimeMs: stats.mtimeMs, ctimeMs: stats.ctimeMs, size: stats.size });
            }
        }
        await this.parse(changed);
        if (!this.closed && (changed.length > 0 || removed > 0)) this.scheduleSave();
    }

    private async parse(entries: readonly ScanEntry[], reuse?: PriorityFiles, afterPriority?: Promise<void>): Promise<void> {
        if (entries.length === 0) return;
        const items: ParseItem[] = entries.map(({path, size}) => ({path, size, offset: reuse?.offsets.get(path)}));
        const stats = new Map(entries.map((entry) => [entry.path, entry]));
        const ingest = (item: ParseItem, parsed: IndexedSource | null): void => {
            const entry = stats.get(item.path)!;
            if (parsed) this.ingest(entry, parsed.lang, parsed.symbols, parsed.refs);
            else {
                this.remove(item.path);
                this.skipped.set(item.path, entry);
            }
        };
        const parser = await parserForIndex();
        // Closing the server may have cancelled the preloader. Don't spin up
        // new workers or start an inline parse after shutdown.
        if (this.closed) return;
        if (!reuse && items.length <= INLINE_PARSE_LIMIT) {
            const results = await parseFiles(this.root, items, parser);
            for (let i = 0; i < items.length; i++) ingest(items[i], results[i]);
        } else {
            await parseInWorkers(this.root, items, ingest, parser, reuse?.bytes, afterPriority);
        }
    }

    private ingest(entry: ScanEntry, lang: LanguageId, symbolTuples: SymbolTuple[], refTuples: RefTuple[]): void {
        const {path, mtimeMs, ctimeMs, size} = entry;
        this.remove(path);
        const file: CodeFile = {
            path, lang, mtimeMs, ctimeMs, size,
            symbols: new Array(symbolTuples.length),
            refs: new Array(refTuples.length),
            index: this,
        };
        for (let i = 0; i < symbolTuples.length; i++) {
            const [name, kind, start, end, owner, signature] = symbolTuples[i];
            const words = splitWords(name);
            const symbol: CodeSymbol = {
                name, kind: SYMBOL_KINDS[kind], start, end, owner, signature, wordCount: words.length, ordinal: i, file, calls: [],
            };
            file.symbols[i] = symbol;
            addTo(this.defsByName, name, symbol);
            for (const word of words) addTo(this.defsByWord, word, symbol);
        }
        for (let i = 0; i < refTuples.length; i++) {
            const [name, kind, line, from] = refTuples[i];
            const owner = from >= 0 ? file.symbols[from] : null;
            const ref: CodeRef = { name, kind: REF_KINDS[kind], line, from: owner, ordinal: i, file };
            file.refs[i] = ref;
            owner?.calls.push(ref);
            addTo(this.refsByName, name, ref);
        }
        this.symbolCount += symbolTuples.length;
        this.files.set(path, file);
    }

    private remove(path: string): boolean {
        if (this.skipped.delete(path)) return true;
        const file = this.files.get(path);
        if (!file) return false;
        for (const symbol of file.symbols) {
            removeFrom(this.defsByName, symbol.name, symbol);
            for (const word of splitWords(symbol.name)) removeFrom(this.defsByWord, word, symbol);
        }
        for (const ref of file.refs) removeFrom(this.refsByName, ref.name, ref);
        this.symbolCount -= file.symbols.length;
        this.files.delete(path);
        return true;
    }

    private removeTree(path: string): number {
        if (this.remove(path)) return 1;
        const prefix = `${path}/`;
        let removed = 0;
        for (const candidate of [...this.files.keys(), ...this.skipped.keys()]) {
            if (candidate.startsWith(prefix) && this.remove(candidate)) removed++;
        }
        const watcher = this.dirWatchers.get(path);
        if (watcher) {
            watcher.close();
            this.dirWatchers.delete(path);
        }
        return removed;
    }

    private loadCache(): void {
        try {
            const payload = readSnapshot(readFileSync(this.cachePath));
            if (payload.version !== CACHE_VERSION || payload.root !== this.root) return;
            for (const entry of payload.skipped) this.skipped.set(entry.path, entry);
            restoreSnapshot(this, payload);
        } catch {
            this.skipped.clear();
            this.files.clear();
            this.defsByName.clear();
            this.defsByWord.clear();
            this.refsByName.clear();
            this.symbolCount = 0;
        }
    }

    private snapshot(): Buffer {
        return writeSnapshot(CACHE_VERSION, this, [...this.skipped.values()]);
    }

    private scheduleSave(): void {
        this.unsaved = true;
        if (this.saveTimer) return;
        this.saveTimer = setTimeout(() => {
            this.saveTimer = null;
            void this.save();
        }, SAVE_DELAY_MS);
        this.saveTimer.unref();
    }

    // Publish only complete snapshots. A final, synchronous save on close
    // supersedes any background write that has not finished yet.
    private async save(closing = false): Promise<void> {
        this.unsaved = false;
        const temporary = this.cachePath + "." + randomUUID() + ".tmp";
        this.pendingSave = temporary;
        try {
            mkdirSync(dirname(this.cachePath), { recursive: true });
            const bytes = this.snapshot();
            if (closing) writeFileSync(temporary, bytes, {mode: 0o600});
            else await writeFile(temporary, bytes, {mode: 0o600});
            if (this.pendingSave === temporary) {
                renameSync(temporary, this.cachePath);
                return;
            }
        } catch (error) {
            if (this.pendingSave === temporary) this.unsaved = true;
            log("warning", `Failed to save code index for ${this.root}`, error);
        } finally {
            if (this.pendingSave === temporary) this.pendingSave = undefined;
        }
        try { unlinkSync(temporary); } catch { /* No temporary file to remove. */ }
    }

    private onEvent(path: string | null): void {
        if (!path) {
            this.rescan = true;
            return;
        }
        const relative = toRelative(path);
        const segments = relative.split("/");
        if (segments.some((segment) => IGNORED_DIRS.has(segment))) return;
        if (segments[segments.length - 1] === ".gitignore" || this.dirty.size >= MAX_DIRTY) {
            this.rescan = true;
            this.dirty.clear();
            return;
        }
        if (!this.rescan) this.dirty.add(relative);
    }

    private onWatchError(error: unknown): void {
        log("warning", `File watching stopped for ${this.root}; falling back to rescans`, error);
        this.stopWatching();
    }

    private watch(dirs: readonly string[]): void {
        if (this.watching) {
            if (!RECURSIVE_WATCH) this.watchDirs(dirs);
            return;
        }
        try {
            if (RECURSIVE_WATCH) {
                this.rootWatcher = watch(this.root, { recursive: true, persistent: false }, (_event, name) => this.onEvent(name));
                this.rootWatcher.on("error", (error) => this.onWatchError(error));
                this.watching = true;
            } else if (dirs.length <= MAX_LINUX_WATCHED_DIRS) {
                this.watching = true;
                this.watchDirs(dirs);
            }
        } catch (error) {
            this.onWatchError(error);
        }
    }

    private watchDirs(dirs: readonly string[]): void {
        for (const dir of dirs) {
            if (this.dirWatchers.has(dir)) continue;
            if (this.dirWatchers.size >= MAX_LINUX_WATCHED_DIRS) {
                this.onWatchError(new Error(`More than ${MAX_LINUX_WATCHED_DIRS} directories`));
                return;
            }
            try {
                const watcher = watch(join(this.root, dir), { persistent: false }, (_event, name) =>
                    this.onEvent(name ? (dir ? `${dir}/${name}` : name) : null)
                );
                watcher.on("error", () => {
                    watcher.close();
                    this.dirWatchers.delete(dir);
                    this.rescan = true;
                });
                this.dirWatchers.set(dir, watcher);
            } catch (error) {
                // Persistent watcher limits must fall back to a scan on the
                // next request. Retrying immediately may never succeed.
                this.onWatchError(error);
                return;
            }
        }
    }

    private stopWatching(): void {
        this.watching = false;
        this.rootWatcher?.close();
        this.rootWatcher = null;
        for (const watcher of this.dirWatchers.values()) watcher.close();
        this.dirWatchers.clear();
    }
}
