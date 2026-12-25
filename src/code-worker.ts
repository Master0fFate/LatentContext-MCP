import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parentPort } from "node:worker_threads";
import type { LanguageId } from "./code-languages.js";
import { parseSource, type ParsedFile } from "./code-parser.js";
import { searchText, type TextRequest } from "./code-text.js";
import { scanTree } from "./code-scan.js";

export interface ParseItem {
    path: string;
    lang: LanguageId;
}

export type WorkerTask =
    | { kind: "text"; root: string; request: TextRequest }
    | { kind: "scan"; root: string; maxFiles: number; candidates?: { scope: string; names: string[] } }
    | { kind: "parse"; root: string; files: ParseItem[] };

export async function parseFiles(root: string, files: readonly ParseItem[]): Promise<Array<ParsedFile | null>> {
    const results: Array<ParsedFile | null> = [];
    for (const file of files) {
        try {
            results.push(await parseSource(file.lang, readFileSync(join(root, file.path), "utf8")));
        } catch {
            results.push(null);
        }
    }
    return results;
}

parentPort?.on("message", (task: WorkerTask) => {
    const work = Promise.resolve().then(async () => {
        if (task.kind === "scan") {
            const result = scanTree(task.root, "", task.maxFiles);
            if (task.candidates) {
                const { scope, names } = task.candidates;
                result.files = result.files.filter(({path}) => {
                    if (path !== scope && !path.startsWith(scope + "/")) return false;
                    try {
                        const source = readFileSync(join(task.root, path), "utf8");
                        return names.some(name => source.includes(name));
                    } catch { return false; }
                });
                result.dirs = [];
            }
            return result;
        }
        if (task.kind === "text") return searchText(task.root, task.request);
        return parseFiles(task.root, task.files);
    });
    work.then(
        (result) => parentPort!.postMessage({ result }),
        (error: unknown) => parentPort!.postMessage({ error: error instanceof Error ? error.message : String(error) })
    );
});
