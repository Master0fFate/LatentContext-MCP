// Build only the pinned Tree-sitter C files. Neither package install scripts nor
// a parser generator run here. The resulting library travels inside the binary.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { availableParallelism } from "node:os";
import { suffix } from "bun:ffi";
import { LANGUAGES, type LanguageId } from "../src/code-languages.js";
import sources from "../native/sources.json" with {type: "json"};

const dir = resolve("dist/native");
const cache = join(dir, "sources");
const runtime = "tree-sitter/tree-sitter";
const compiler = process.env.CC || (process.platform === "win32" ? "clang" : "cc");
const shared = join(dir, "latent-parser." + suffix);

const hash = (data: Uint8Array | string) => createHash("sha256").update(data).digest("hex");

async function getSource(repo: string, version: string, digest: string) {
    const archive = join(cache, digest + ".tgz");
    const ref = version.startsWith("v") ? "refs/tags/" + version : version;
    const url = "https://codeload.github.com/" + repo + "/tar.gz/" + ref;
    let data: Uint8Array;
    if (existsSync(archive)) {
        data = readFileSync(archive);
        if (hash(data) !== digest) throw Error("Invalid source archive " + archive);
    } else {
        for (let attempt = 1; ; attempt++) {
            try {
                const response = await fetch(url, {signal: AbortSignal.timeout(60_000)});
                if (!response.ok) throw Error(url + " returned " + response.status);
                data = await response.bytes();
                break;
            } catch (error) {
                if (attempt === 3) throw error;
                await Bun.sleep(500 * attempt);
            }
        }
        if (hash(data) !== digest) throw Error("Checksum mismatch for " + url);
        writeFileSync(archive, data);
    }
    const folder = join(dir, repo.split("/")[1] + "-" + version.replace(/^v/, ""));
    const glob = repo === runtime ? ["*/lib/src/**", "*/lib/include/**"] : ["**/src/**", "*/common/**"];
    await new Bun.Archive(data).extract(dir, { glob: [...glob, "*/LICENSE*", "*/NOTICE"] });
    return folder;
}

async function run(args: string[]) {
    const child = Bun.spawn([compiler, ...args], { stdout: "inherit", stderr: "inherit" });
    if (await child.exited !== 0) throw Error("Failed to build " + args.at(-1));
}

export async function buildParser(): Promise<string> {
    mkdirSync(cache, { recursive: true });
    const flags = ["-O3", "-DNDEBUG", "-DTREE_SITTER_HIDE_SYMBOLS", "-std=gnu11"];
    if (process.platform !== "win32") flags.push("-fPIC", "-fvisibility=hidden");
    const tag = hash(JSON.stringify([compiler, flags, sources, process.platform, process.arch]));
    const lines: string[] = [];
    const licenses: string[] = [];
    const objects: string[] = [];
    const tasks: Array<() => Promise<void>> = [];
    function compile(name: string, path: string, includes: string[], id: string) {
        const out = join(dir, name + "-" + id.slice(0, 16) + ".o");
        objects.push(out);
        if (existsSync(out)) return;
        tasks.push(() => run([...flags, ...includes.map(i => "-I" + i), "-c", path, "-o", out]));
    }
    const entries = Object.entries(sources);
    const roots = await Promise.all(entries.map(([repo, [version, digest]]) => getSource(repo, version, digest)));
    for (const [i, [repo, [version]]] of entries.entries()) {
        const root = roots[i];
        const license = existsSync(join(root, "LICENSE")) ? "LICENSE" : "LICENSE.md";
        const notice = join(root, "NOTICE");
        licenses.push(repo + " " + version + "\n\n" + readFileSync(join(root, license), "utf8").trim() +
            (existsSync(notice) ? "\n\n" + readFileSync(notice, "utf8").trim() : ""));
        if (repo === runtime) continue;
        const language = repo.split("/")[1].slice("tree-sitter-".length).replace("-", "_");
        for (const name of language === "typescript" ? ["typescript", "tsx"] : [language]) {
            const src = join(root, ["typescript", "tsx", "php"].includes(name) ? name : "", "src");
            const key = (name === "c_sharp" ? "csharp" : name) as LanguageId;
            lines.push("LANGUAGE(" + key + ", tree_sitter_" + name + ", " + JSON.stringify(LANGUAGES[key].query) + ")");
            compile(name, join(src, "parser.c"), [src], tag);
            if (existsSync(join(src, "scanner.c"))) compile(name + "-scanner", join(src, "scanner.c"), [src], tag);
        }
    }
    if (lines.length !== Object.keys(LANGUAGES).length) throw Error("Incomplete native grammar list");
    writeFileSync(join(dir, "languages.h"), lines.join("\n") + "\n");
    writeFileSync("dist/TREE-SITTER-LICENSES.txt", licenses.join("\n\n---\n\n") + "\n");
    const lib = join(dir, "tree-sitter-" + sources[runtime][0].slice(1), "lib");
    const headers = ["-I" + join(lib, "include"), "-I" + join(lib, "src"), "-I" + dir];
    await Promise.all(Array.from({length: Math.min(availableParallelism(), 4)}, async () => {
        for (let task; (task = tasks.shift());) await task();
    }));
    const compilerKey = hash(tag + lines.join("") + readFileSync("native/compile.c", "utf8"));
    const generator = join(dir, "compile-" + compilerKey.slice(0, 16) + (process.platform === "win32" ? ".exe" : ""));
    if (!existsSync(generator)) await run([...flags, ...headers, "native/compile.c", ...objects, "-o", generator]);
    const gen = Bun.spawn([generator], {stdout: "pipe", stderr: "inherit"});
    const queries = await new Response(gen.stdout).text();
    if (await gen.exited !== 0 || !queries) throw Error("Failed to precompile Tree-sitter queries");
    writeFileSync(join(dir, "queries.h"), queries);
    const bridge = join(dir, "index-" + hash(tag + queries + readFileSync("native/parser.c", "utf8")).slice(0, 16) + ".o");
    if (!existsSync(bridge)) await run([...flags, ...headers, "-c", "native/parser.c", "-o", bridge]);
    await run([process.platform === "darwin" ? "-dynamiclib" : "-shared", ...objects, bridge, "-o", shared]);
    return shared;
}

if (import.meta.main) await buildParser();
