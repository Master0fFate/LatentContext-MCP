// bun benchmarks/detection.ts [--native] /path/to/checkout [...]
// Compare the same bytes with their usual grammar and with no filename hints.
import { suffix } from "bun:ffi";
import { nativeBatch } from "../src/code-native.js";
import { copyFileSync, mkdtempSync, rmSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { languageForPath } from "../src/code-languages.js";
import { parseSource } from "../src/code-parser.js";
import { scanTree } from "../src/code-scan.js";
import { parseFiles } from "../src/code-worker.js";

const projects = process.argv.slice(2);
const native = projects[0] === "--native";
if (native) projects.shift();
const library = native ? resolve("dist/native/latent-parser." + suffix) : null;
if (library) {
    const batch = nativeBatch(library);
    if (!batch) throw Error("Build the native parsers before using --native.");
    batch.close();
}
if (projects.length === 0 || process.env.LATENTCONTEXT_EXTENSIONS) {
    throw Error("Provide project directories and unset LATENTCONTEXT_EXTENSIONS.");
}
for (const project of projects) {
    const root = resolve(project);
    const dir = mkdtempSync(join(tmpdir(), "lc-mask-"));
    const misses: string[] = [];
    let files = 0, expected = 0, recovered = 0, extra = 0;
    try {
        for (const {path} of scanTree(root).files) {
            const lang = languageForPath(path);
            if (!lang) continue;
            const source = join(root, path);
            const original = await parseSource(lang, readFileSync(source, "utf8"));
            const masked = String(files++);
            copyFileSync(source, join(dir, masked));
            const [detected] = await parseFiles(dir, [{path: masked}], library);
            const remaining = new Set((detected?.symbols ?? []).map(([name, , line]) => line + ":" + name));
            const keys = new Set(original.symbols.map(([name, , line]) => line + ":" + name));
            expected += keys.size;
            for (const key of keys) {
                if (remaining.delete(key)) recovered++;
                else if (misses.length < 12) misses.push(path + ":" + key);
            }
            extra += remaining.size;
        }
        console.log(JSON.stringify({ project: basename(root), files, expected, recovered, extra, misses }));
    } finally {
        rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 200});
    }
}
