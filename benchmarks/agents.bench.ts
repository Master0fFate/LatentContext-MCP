import manifest from "../package.json" with { type: "json" };
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { countTokens } from "../src/token-counter.js";

const baseline = process.env.LC_V4_ENTRY;
if (!baseline) throw Error("Set LC_V4_ENTRY to v4.0.0 dist/index.js with its dependencies installed");
const binary = resolve(process.env.LC_BINARY ?? "dist/latentcontext");
const runs = 25;
const sizes = [64, 256, 1024, 2048, 4096];
// Fixed, hand-checked definition and invocation lines in the v4.0.0 tree.
const real = [
    { query: "getActiveSession", locations: ["database.ts:810", "session.ts:63"] },
    { query: "getVectorCount", locations: ["database.ts:677", "database.ts:724", "vector-store.ts:306"] },
    { query: "closeDatabase", locations: ["database.ts:272", "index.ts:111"] },
    { query: "logAccess", locations: ["database.ts:686", "context-assembler.ts:374"] },
    { query: "getSummariesByTierAndSession", locations: ["database.ts:555", "memory-manager.ts:192",
        "memory-manager.ts:565", "memory-manager.ts:616", "context-assembler.ts:286"] },
];
const work = mkdtempSync(join(tmpdir(), "lc-agents-"));
const round = (x: number) => Number(x.toFixed(3));
const mean = (a: number[]) => round(a.reduce((sum, n) => sum + n, 0) / a.length);
const p95 = (a: number[]) => round(a.toSorted((x, y) => x - y)[Math.ceil(.95 * a.length) - 1]);
function task(i: number) {
    const id = (i * 13 + 7) % 32;
    return { id, query: "priceOrder" + id, locations: [`price${id}.ts:2`, `order${id}.ts:7`] };
}
function project(root: string, files: number) {
    mkdirSync(root);
    for (let i = 0; i < files / 2; i++) {
        writeFileSync(join(root, `price${i}.ts`), `// Calculate total in cents
export function priceOrder${i}(unit: number, quantity: number, discount: number) {
    if (quantity <= 0) throw new RangeError("Invalid item count");
    const subtotal = unit * quantity;
    const reduction = Math.min(discount, subtotal);
    return Math.max(0, Math.round(subtotal - reduction));
}
`);
        writeFileSync(join(root, `order${i}.ts`), `import { priceOrder${i} } from "./price${i}";
type Item = { price: number; count: number; discount: number };

export function checkout${i}(items: Item[]) {
    let total = 0;
    for (const item of items) {
        total += priceOrder${i}(item.price, item.count, item.discount);
    }
    return total;
}
`);
    }
}
async function measure(files: number, name: string, call: (query: string) => Promise<[string,string]>, start?: number) {
    const times = [], texts: string[] = [], results: string[] = [];
    let firstMs = 0;
    for (let i = -1; i < runs; i++) {
        const { query, locations } = files === 0 ? real[(i+1) % real.length] : task(i + 1);
        const t = performance.now();
        const [text, rendered] = await call(query);
        const stop = performance.now();
        for (const location of locations) {
            const [file, line] = location.split(":");
            assert.ok(text.includes(location) || text.split("## " + file + "\n")[1]?.split("## ")[0].includes("L" + line + "-"),
                `${name} missed ${location}: ${text.slice(0,500)}`);
        }
        if (i < 0) { firstMs = round(stop - (start ?? t)); continue; }
        times.push(stop - t);
        texts.push(text);
        results.push(rendered);
    }
    console.log(JSON.stringify({ corpus: files ? "orders" : "latent-v4-src", files: files || 24, name, runs, firstMs: name.endsWith("-source") ? null : firstMs, meanMs: mean(times), p95Ms: p95(times),
        textTokens: mean(texts.map(countTokens)), resultTokens: mean(results.map(countTokens)) }));
}
try {
    for (const files of [0, ...sizes]) {
        const root = files ? join(work, String(files)) : resolve(dirname(baseline), "../src");
        if (files) project(root, files);
        for (const context of [0, 10]) {
            await measure(files, context ? "rg-context" : "rg", async query => {
                const text = execFileSync("rg", ["--no-config", "--no-heading", "-n", "-w", "-C", String(context), query, "."],
                    { cwd: root, encoding: "utf8" }).replaceAll("\\", "/");
                return [text, text];
            });
        }
        const versions = process.env.LC_PREVIOUS ? ["4.0.0", "4.1.0", manifest.version] : ["4.0.0", manifest.version];
        const offset = Number(process.env.LC_OFFSET ?? 0) % versions.length;
        for (const version of versions.slice(offset).concat(versions.slice(0, offset))) {
            const legacy = version === "4.0.0";
            const data = join(work, "data-" + files + "-" + version);
            mkdirSync(data);
            writeFileSync(join(data, "latentcontext.config.json"), '{"embedding":{"provider":"none"}}');
            const client = new Client({ name: "navigation-bench", version: "1" });
            const start = performance.now();
            try {
                await client.connect(new StdioClientTransport({command: legacy ? "node" : version === "4.1.0" ? resolve(process.env.LC_PREVIOUS!) : binary,
                    args: legacy ? [resolve(baseline)] : [], cwd: root,
                    env: { LATENTCONTEXT_CODE_ROOT: root, LATENTCONTEXT_DATA_DIR: data } }));
                for (const mode of legacy ? ["default"] : ["callers", "source"]) {
                    await measure(files, version + "-" + mode, async query => {
                        const result = await client.callTool({ name: "code_explore", arguments: legacy ? { query } : { query, mode } });
                        assert.ok(!result.isError, JSON.stringify(result));
                        assert.equal((result.structuredContent as { indexedFiles: number }).indexedFiles, files || 24);
                        return [(result.content as { text: string }[])[0].text, JSON.stringify(result)];
                    }, mode === "source" ? undefined : start);
                }
            } finally { await client.close(); }
        }
    }
} finally { rmSync(work, { recursive: true, force: true }); }
