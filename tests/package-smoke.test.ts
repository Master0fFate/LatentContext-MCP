import assert from "node:assert/strict";
import { copyFileSync, chmodSync, mkdtempSync, writeFileSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "bun:test";
import { removeServerDirectory } from "./cleanup.js";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

test("isolated executable indexes workers, tracks edits and runs a review over stdio", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-binary-"));
    const binary = join(dir, process.platform === "win32" ? "server.exe" : "server");
    const client = new Client({ name: "standalone-qa", version: "1" });
    const dataDir = join(dir, ".latentcontext");
    const config = process.env.LC_MODEL;
    try {
        copyFileSync(resolve(process.env.LC_BINARY ?? "dist/latentcontext" + (process.platform === "win32" ? ".exe" : "")), binary);
        chmodSync(binary, 0o755);
        const src = "export function computeTax(total: number) { return total * 0.18; }";
        writeFileSync(join(dir, "rates.ts"), src);
        writeFileSync(join(dir, "checkout.ts"), "export function checkout() { return computeTax(100); }");
        for (let i = 0; i < 160; i++) writeFileSync(join(dir, i + ".py"), `def invoice${i}():\n    return ${i}\n`);
        writeFileSync(join(dir, ".gitignore"), "private.ts\n");
        writeFileSync(join(dir, "private.ts"), "function computeTax() {}");
        writeFileSync(join(dir, "config.json"), JSON.stringify({
            embedding: config ? { provider: "local", model: config } : { provider: "none" }
        }));
        const transport = new StdioClientTransport({ command: binary, cwd: dir, env: {
            LATENTCONTEXT_CODE_ROOT: dir, LATENTCONTEXT_DATA_DIR: dataDir,
            LATENTCONTEXT_WASM_ONLY: process.env.LATENTCONTEXT_WASM_ONLY ?? "0",
            LATENTCONTEXT_CONFIG: join(dir, "config.json"), LATENTCONTEXT_HIDE_CONSOLE: "0",
        }, stderr: "pipe" });
        await client.connect(transport, { timeout: 10000 });
        async function call(name: string, args: Record<string, unknown>) {
            const result = await client.callTool({ name, arguments: args }, undefined, { timeout: 15000 });
            const text = (result.content as Array<{ text: string }>)[0].text;
            assert.ok(!result.isError, text);
            return { text, data: result.structuredContent as Record<string, unknown> };
        }
        const query = "computeTax";
        const callers = await call("code_explore", { query, mode: "callers" });
        assert.match(callers.text, /checkout checkout.ts:1/);
        assert.doesNotMatch(callers.text, /private.ts/);
        assert.equal(callers.data.indexedFiles, 162);
        const log = readFileSync(join(dataDir, "server.log"), "utf8");
        if (process.env.LATENTCONTEXT_WASM_ONLY === "1") assert.match(log, /Code parser: wasm/);
        else if (process.env.LC_REQUIRE_NATIVE === "1") assert.match(log, /Code parser: native/);
        const batch = await call("code_explore", { query: "invoice1 computeTax", mode: "lookup" });
        assert.match(batch.text, /invoice1 1.py:1/);
        assert.match(batch.text, /computeTax rates.ts:1/);
        assert.ok((await call("code_explore", { query })).text.includes(src));
        writeFileSync(join(dir, "rates.ts"), src.replace("computeTax", "estimateDuty"));
        for (let i = 0; i < 30; i++) {
            await Bun.sleep(100);
            if ((await call("code_explore", { query: "estimateDuty", mode: "lookup" })).text.includes("estimateDuty rates.ts:1")) break;
            assert.ok(i < 29, "watcher did not refresh the changed symbol");
        }
        const start = await call("review_start", { steps: ["Check rate calculation"] });
        assert.equal(start.data.profile, "universal-auditor-general-v3");
        const review_id = start.data.reviewId;
        const chunk = await call("review_chunk", { review_id, step: 1, file: "rates.ts", code: "function broken( {" });
        assert.match(chunk.text, /medium syntax/);
        const conflict = await call("review_chunk", { review_id, step: 1, file: "rates.ts", code: "<<<<<<< HEAD" });
        assert.match(conflict.text, /NEEDS_WORK/);
        await call("review_status", { review_id });
        await call("review_end", { review_id });
        if (config) {
            for (const content of ["The mechanic repaired the automobile engine and replaced all four tires yesterday.",
                "The orchard produced enough apples and pears for a successful harvest this season."]) {
                await call("memory_store", { memory_type: "summary", content });
            }
            const result = await call("memory_retrieve", { query: "car maintenance", mode: "hybrid", token_budget: 60 });
            assert.match(result.text, /automobile/);
            assert.equal((await call("memory_status", {})).data.embeddingStatus, "ready");
        }

        // Exercise the documented calls verbatim against the isolated executable.
        const readme = readFileSync(resolve("README.md"), "utf8");
        const block = /### Try session memory[\s\S]*?\x60{3}text\r?\n([\s\S]*?)\r?\n\x60{3}/.exec(readme);
        assert.ok(block, "missing session memory example");
        const calls = block[1].split(/\r?\n/).map(line => {
            const space = line.indexOf(" ");
            return { name: line.slice(0, space), args: JSON.parse(line.slice(space + 1)) };
        });
        assert.deepEqual(calls.map(c => c.name), ["session_start", "memory_store", "memory_retrieve"]);
        const [startSession, store, retrieve] = calls;
        await call(startSession.name, startSession.args);
        await call(store.name, store.args);
        const result = await call(retrieve.name, retrieve.args);
        assert.ok(result.text.includes(store.args.content), "the README checklist must be retrievable");
    } catch (error) {
        try { console.error(readFileSync(join(dataDir, "server.log"), "utf8").slice(-1800)); } catch {}
        throw error;
    } finally {
        await client.close();
        await removeServerDirectory(dir);
    }
});

test("restarting with an unchanged graph skips parser setup and an edit reparses only one file", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-restart-"));
    const dataDir = join(dir, ".latentcontext");
    const binary = resolve(process.env.LC_BINARY ?? "dist/latentcontext" + (process.platform === "win32" ? ".exe" : ""));
    async function launch(query: string) {
        const client = new Client({name: "restart-qa", version: "1"});
        try {
            await client.connect(new StdioClientTransport({command: binary, cwd: dir, env: {
                LATENTCONTEXT_CODE_ROOT: dir, LATENTCONTEXT_DATA_DIR: dataDir,
                LATENTCONTEXT_HIDE_CONSOLE: "0", LATENTCONTEXT_WASM_ONLY: process.env.LATENTCONTEXT_WASM_ONLY ?? "0",
            }, stderr: "pipe"}));
            const response = await client.callTool({name: "code_explore", arguments: {mode: "source", query}});
            assert.ok(!response.isError);
            assert.equal((response.structuredContent as Record<string, unknown>).indexedFiles, 150);
            assert.match((response.content as Array<{text: string}>)[0].text, new RegExp("function " + query));
        } finally {
            await client.close();
        }
        return readFileSync(join(dataDir, "server.log"), "utf8");
    }
    try {
        for (let i = 0; i < 150; i++) {
            writeFileSync(join(dir, i + ".js"), `export function runTask${i}() { return ${i} }`);
        }
        assert.match(await launch("runTask0"), /150 parsed, 0 removed/);
        const unchanged = await launch("runTask0");
        assert.match(unchanged, /symbols, 0 parsed, 0 removed/);
        assert.doesNotMatch(unchanged, /Code parser:/);
        writeFileSync(join(dir, "0.js"), "export function revisedTask() { return 123 }");
        assert.match(await launch("revisedTask"), /symbols, 1 parsed, 0 removed/);
    } finally {
        await removeServerDirectory(dir);
    }
});
