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
const POOL_SIZE = Math.max(1, Math.min(availableParallelism() - 1, 8));
const PARSE_CHUNK = 128;
const IDLE_MS = 30_000;

const slots: Slot[] = [];
const waiting: Array<{ resolve: (slot: Slot) => void; reject: (error: Error) => void }> = [];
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
    slot.worker.on("message", (message: { result?: unknown; error?: string }) => {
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

function take(): Promise<Slot> {
    if (idleTimer) {
        clearTimeout(idleTimer);
        idleTimer = null;
    }
    const idle = slots.find((slot) => !slot.busy);
    if (idle) {
        idle.busy = true;
        return Promise.resolve(idle);
    }
    if (slots.length < POOL_SIZE) return Promise.resolve(spawn());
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

async function run<T>(task: WorkerTask): Promise<T> {
    const slot = await take();
    try {
        return await new Promise<T>((resolve, reject) => {
            slot.pending = { resolve: resolve as (value: unknown) => void, reject };
            slot.worker.postMessage(task);
        });
    } finally {
        release(slot);
    }
}

export function scanInWorker(root: string, maxFiles: number, candidates?: { scope: string; names: string[] }): Promise<ScanResult> {
    return run<ScanResult>({ kind: "scan", root, maxFiles, candidates });
}

export async function priorityPaths(root: string, paths: string[], names: string[]): Promise<Set<string>> {
    const size = Math.ceil(paths.length / POOL_SIZE);
    const jobs: Promise<string[]>[] = [];
    for (let i = 0; i < paths.length; i += size) {
        jobs.push(run<string[]>({kind: "priority", root, paths: paths.slice(i, i + size), names}));
    }
    return new Set((await Promise.all(jobs)).flat());
}

export async function parseInWorkers(
    root: string,
    files: readonly ParseItem[],
    onParsed: (item: ParseItem, parsed: IndexedSource | null) => void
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
        const count = Math.ceil(group.length / PARSE_CHUNK);
        const start = chunks.length;
        for (let i = 0; i < count; i++) chunks.push([]);
        for (let i = 0; i < group.length; i++) chunks[start + i % count].push(group[i]);
    }
    chunks.sort((a, b) => b[0].size - a[0].size);
    // Bound the queue so closing a server during warmup doesn't restart
    // retired workers or block a separate text request behind the entire tree.
    let next = 0;
    async function drain(): Promise<void> {
        while (next < chunks.length) {
            const chunk = chunks[next++];
            const results = await run<Array<IndexedSource | null>>({ kind: "parse", root, files: chunk });
            for (let i = 0; i < chunk.length; i++) onParsed(chunk[i], results[i]);
        }
    }
    await Promise.all(Array.from({ length: Math.min(POOL_SIZE, chunks.length) }, drain));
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
