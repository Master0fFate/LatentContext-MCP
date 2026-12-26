import { log } from "./logger.js";
import { parserPath } from "./code-native.js";
import { parserAsset } from "./parser-asset.js";
import { availableParallelism } from "node:os";
import { extname } from "node:path";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import { languageForPath } from "./code-languages.js";
import type { TextHits, TextRequest } from "./code-text.js";
import type { ScanResult } from "./code-scan.js";
import type { IndexedSource, ParseItem, WorkerTask } from "./code-worker.js";

interface Slot {
    worker: Worker;
    busy: boolean;
    alive: boolean;
    pending: { resolve: (value: unknown) => void; reject: (error: Error) => void } | null;
}

const WORKER_URL = extname(fileURLToPath(import.meta.url)) === ".ts"
    ? new URL("./code-worker.ts", import.meta.url) : "./code-worker.js";
// Keep a core for the host, graph ingestion and stdio on larger machines.
// Two-core runners can still overlap the first hit with background parsing.
const cores = availableParallelism();
const POOL_SIZE = cores <= 2 ? Math.max(1, cores) : Math.min(cores - 1, 8);
// On three-core hosts use the third worker for a direct native build or
// after a priority lookup. Leave a core for the host on larger machines.
const BULK_SIZE = Math.max(POOL_SIZE, Math.min(cores, 3));
const PARSE_CHUNK = 128;
const TARGET_BATCH_BYTES = 512 * 1024;
const MAX_REUSE_BYTES = 32 * 1024 * 1024;
const IDLE_MS = 30_000;

const slots: Slot[] = [];
const waiting: Array<{ resolve: (slot: Slot) => void; reject: (error: Error) => void }> = [];
let native: boolean | undefined;
let idleTimer: NodeJS.Timeout | null = null;

function retire(slot: Slot, error: Error): void {
    if (!slot.alive) return;
    slot.alive = false;
    slots.splice(slots.indexOf(slot), 1);
    slot.pending?.reject(error);
    slot.pending = null;
}

function spawn(): Slot {
    const slot: Slot = { worker: new Worker(WORKER_URL), busy: true, alive: true, pending: null };
    slot.worker.unref();
    slot.worker.on("message", (message: { result?: unknown; error?: string; native?: boolean }) => {
        if (message.native !== undefined && message.native !== native) {
            native = message.native;
            log("debug", "Code parser: " + (native ? "native" : "wasm"));
        }
        const pending = slot.pending;
        slot.pending = null;
        if (message.error !== undefined) pending?.reject(new Error(message.error));
        else pending?.resolve(message.result);
    });
    slot.worker.on("error", (error) => retire(slot, error));
    slot.worker.on("exit", (code) => retire(slot, new Error(`Code worker exited with code ${code}`)));
    slots.push(slot);
    return slot;
}

function take(limit: number): Slot | Promise<Slot> {
    if (idleTimer) {
        clearTimeout(idleTimer);
        idleTimer = null;
    }
    const idle = slots.find((slot) => !slot.busy);
    if (idle) {
        idle.busy = true;
        return idle;
    }
    if (slots.length < limit) return spawn();
    return new Promise((resolve, reject) => waiting.push({ resolve, reject }));
}

function release(slot: Slot): void {
    const next = waiting.shift();
    if (next) {
        next.resolve(slot.alive ? slot : spawn());
        return;
    }
    slot.busy = false;
    if (!idleTimer && slots.every((candidate) => !candidate.busy)) {
        idleTimer = setTimeout(shutdownPool, IDLE_MS);
        idleTimer.unref();
    }
}

async function run<T>(task: WorkerTask, limit = POOL_SIZE): Promise<T> {
    // Send work to a free thread synchronously so the main thread can
    // restore an existing snapshot while that worker scans the filesystem.
    const available = take(limit);
    const slot = available instanceof Promise ? await available : available;
    try {
        return await new Promise<T>((resolve, reject) => {
            slot.pending = { resolve: resolve as (value: unknown) => void, reject };
            slot.worker.postMessage(task);
        });
    } finally {
        release(slot);
    }
}

// A saved graph still needs a filesystem scan. Start one idle worker while
// the database opens, without reading any project files or loading a parser.
export function prepareScanWorker(): void {
    if (slots.length || POOL_SIZE === 1) return;
    try {
        release(spawn());
    } catch (error) {
        log("debug", "Could not start scan worker early", error);
    }
}

export function scanInWorker(root: string, maxFiles: number, candidates?: { scope: string; names: string[] }): Promise<ScanResult> {
    return run<ScanResult>({ kind: "scan", root, maxFiles, candidates });
}

// On a fresh index, let the OS verify and load the shared library in parallel
// with directory traversal. One task serves all roots. Cached indexes with no
// changes don't touch the parser library at all.
let library: Promise<string | null> | undefined;
export function prepareParser(): void {
    if (parserAsset && POOL_SIZE > 1 && process.env.LATENTCONTEXT_WASM_ONLY !== "1") {
        library ??= run<string | null>({kind: "prepare"}).catch(() => null);
    }
}

export function parserForIndex(): Promise<string | null> {
    return library ??= Promise.resolve(parserPath());
}

export interface PriorityFiles {
    first: Set<string>;
    offsets: Map<string, number>;
    bytes: SharedArrayBuffer;
}

// Only the first cold scan gets this bounded read-through buffer. Each worker
// owns disjoint slots, with a one-byte ready flag. Missing, resized and excess
// files take the normal read path. Watcher updates never reuse these bytes.
export async function priorityPaths(root: string, entries: readonly ParseItem[], names: string[]): Promise<PriorityFiles> {
    let used = 0;
    const offsets = new Map<string, number>();
    const files = entries.map(({path, size}) => {
        if (used + 1 + size > MAX_REUSE_BYTES) return {path, size};
        const offset = used;
        offsets.set(path, offset);
        used += 1 + size;
        return {path, size, offset};
    });
    const bytes = new SharedArrayBuffer(used);
    // Give idle workers extra batches to steal if a DLL is still loading.
    const size = Math.ceil(files.length / (POOL_SIZE * 4));
    const jobs: Promise<string[]>[] = [];
    for (let i = 0; i < files.length; i += size) {
        jobs.push(run<string[]>({kind: "priority", root, files: files.slice(i, i + size), names, bytes}));
    }
    return {first: new Set((await Promise.all(jobs)).flat()), offsets, bytes};
}

export async function parseInWorkers(
    root: string,
    files: readonly ParseItem[],
    onParsed: (item: ParseItem, parsed: IndexedSource | null) => void,
    parser: string | null,
    bytes?: SharedArrayBuffer,
    afterPriority?: Promise<void>,
): Promise<void> {
    const chunks: ParseItem[][] = [];
    // Keep rare grammars on fewer workers. Spread the biggest files across
    // chunks to avoid leaving one worker with a long tail of large inputs.
    const groups = new Map<string, ParseItem[]>();
    for (const file of files) {
        const key = languageForPath(file.path) ?? "";
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key)!.push(file);
    }
    for (const group of groups.values()) {
        group.sort((a, b) => b.size - a.size);
        const total = group.reduce((sum, file) => sum + file.size, 0);
        const count = Math.min(group.length, Math.ceil(Math.max(group.length / PARSE_CHUNK, total / TARGET_BATCH_BYTES)));
        const start = chunks.length;
        for (let i = 0; i < count; i++) chunks.push([]);
        for (let i = 0; i < group.length; i++) chunks[start + i % count].push(group[i]);
    }
    chunks.sort((a, b) => b[0].size - a[0].size);
    // Bound the queue so closing a server during warmup doesn't restart
    // retired workers or block a separate text request behind the entire tree.
    let next = 0;
    async function drain(limit: number): Promise<void> {
        while (next < chunks.length) {
            const chunk = chunks[next++];
            const results = await run<Array<IndexedSource | null>>({ kind: "parse", root, files: chunk, library: parser, bytes }, limit);
            for (let i = 0; i < chunk.length; i++) onParsed(chunk[i], results[i]);
        }
    }
    const drains = Array.from({ length: Math.min(POOL_SIZE, chunks.length) }, () => drain(POOL_SIZE));
    if (parser && BULK_SIZE > POOL_SIZE && chunks.length > POOL_SIZE) {
        if (!bytes) drains.push(drain(BULK_SIZE));
        else if (afterPriority) {
            // Let the MCP reply run before starting another native worker.
            // A client may also have shut down the pool after that reply.
            drains.push(afterPriority.then(async () => {
                await new Promise<void>(resolve => setImmediate(resolve));
                if (slots.length) await drain(BULK_SIZE);
            }));
        }
    }
    await Promise.all(drains);
}

export function shutdownPool(): void {
    if (idleTimer) {
        clearTimeout(idleTimer);
        idleTimer = null;
    }
    for (const job of waiting.splice(0)) job.reject(new Error("Code worker pool shut down"));
    for (const slot of [...slots]) {
        retire(slot, new Error("Code worker pool shut down"));
        void slot.worker.terminate();
    }
}

export function textInWorker(root: string, request: TextRequest): Promise<TextHits> {
    return run<TextHits>({kind: "text", root, request});
}
