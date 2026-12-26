import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parentPort } from "node:worker_threads";
import { declaredLanguage, inferSyntax } from "./code-detect.js";
import { languageForPath, mappedLanguage, type LanguageId } from "./code-languages.js";
import { probeSource, type ParsedFile } from "./code-parser.js";
import { searchText, type TextRequest } from "./code-text.js";
import { scanTree } from "./code-scan.js";

export interface ParseItem {
    path: string;
    size: number;
}

export interface IndexedSource extends ParsedFile {
    lang: LanguageId;
}

export type WorkerTask =
    | { kind: "priority"; root: string; paths: string[]; names: string[] }
    | { kind: "text"; root: string; request: TextRequest }
    | { kind: "scan"; root: string; maxFiles: number; candidates?: { scope: string; names: string[] } }
    | { kind: "parse"; root: string; files: ParseItem[] };

const utf8 = new TextDecoder("utf-8", { fatal: true });

function readCandidate(root: string, path: string): string | null {
    if (path.toLowerCase().endsWith(".min.js") && !mappedLanguage(path)) return null;
    const bytes = readFileSync(join(root, path));
    if (bytes.includes(0)) return null;
    return utf8.decode(bytes);
}

async function parseFile(root: string, path: string): Promise<IndexedSource | null> {
    const source = readCandidate(root, path);
    if (source === null) return null;
    const override = mappedLanguage(path);
    const hint = override ?? languageForPath(path);
    const declared = override ?? declaredLanguage(source);
    // Keep the fast path for well-formed files with a known suffix, but don't
    // trust a successful parse of unstructured text as evidence of its language.
    const original = hint && await probeSource(hint, source);
    if (hint && original && (override || (original.valid && original.parsed.symbols.length &&
        (!declared || declared === hint)))) {
        return { lang: hint, ...original.parsed };
    }
    const inferred = declared ?? inferSyntax(source, hint);
    if (inferred && inferred !== hint) {
        const candidate = await probeSource(inferred, source);
        if (candidate?.valid) return { lang: inferred, ...candidate.parsed };
        // A node shebang or a JS-looking sample can precede annotations
        // or JSX further down. Prefer a clean parse over a partial one.
        if (inferred === "javascript" || inferred === "typescript") {
            if (original?.valid && (hint === "typescript" || hint === "tsx")) {
                return { lang: hint, ...original.parsed };
            }
            const dialect = hint === "tsx" ? original : await probeSource("tsx", source, false);
            if (dialect?.valid) return { lang: "tsx", ...dialect.parsed };
        }
        // Explicit interpreter lines and ES modules with multiple independent
        // declarations are still useful while part of the tree is incomplete.
        const isModule = (inferred === "typescript" || inferred === "tsx" || inferred === "javascript")
            && /^\s*(?:import\s+.+\s+from\s+["']|export\s+(?:const|type|function|class)\b)/.test(source);
        if (candidate && (declared || (isModule && candidate.parsed.symbols.length >= 2))) {
            return { lang: inferred, ...candidate.parsed };
        }
    }
    return hint && original ? { lang: hint, ...original.parsed } : null;
}

export async function parseFiles(root: string, files: readonly { path: string }[]): Promise<Array<IndexedSource | null>> {
    const results: Array<IndexedSource | null> = [];
    for (const file of files) {
        try {
            results.push(await parseFile(root, file.path));
        } catch {
            results.push(null);
        }
    }
    return results;
}

parentPort?.on("message", (task: WorkerTask) => {
    const work = Promise.resolve().then(async () => {
        if (task.kind === "priority") {
            // Every captured definition and reference is a literal substring of
            // the file. Check bytes before decoding or loading a grammar.
            const needles = task.names.map(name => Buffer.from(name));
            return task.paths.filter(path => {
                try {
                    const bytes = readFileSync(join(task.root, path));
                    return needles.some(needle => bytes.includes(needle));
                } catch {
                    return true; // Let the regular parser retry transient failures.
                }
            });
        }
        if (task.kind === "scan") {
            const result = scanTree(task.root, "", task.maxFiles);
            if (task.candidates) {
                const { scope, names } = task.candidates;
                result.files = result.files.filter(({path}) => {
                    if (path !== scope && !path.startsWith(scope + "/")) return false;
                    try {
                        const source = readCandidate(task.root, path);
                        return source !== null && names.some(name => source.includes(name));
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
