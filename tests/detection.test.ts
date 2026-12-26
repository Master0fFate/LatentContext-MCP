import { test } from "bun:test";
import { removeServerDirectory } from "./cleanup.js";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { detectLanguage } from "../src/code-detect.js";
import { CodeIndex } from "../src/code-index.js";
import { parseFiles } from "../src/code-worker.js";
import { priorityPaths, shutdownPool } from "../src/code-pool.js";

test("language hints use the interpreter, comments and syntax, never a command argument", () => {
    for (const [path, source, expected] of [
        ["run", "\uFEFF#!/usr/bin/env -S python3.12 -u\r\nprint('ok')", "python"],
        ["run.py", "#!/bin/bash -e\necho ok", "bash"],
        ["run.x", "#!/usr/bin/env FOO=1 node --no-warnings", "javascript"],
        ["run", "#!/usr/bin/unknown python", undefined],
        ["run", "# -*- mode: python; coding: utf-8 -*-", "python"],
        ["run", "// vim: set ft=rust :", "rust"],
        ["run.py", "pub fn launch() {}", "rust"],
        ["run", "def café(): pass", "python"],
        ["run", "class 测试:\n    pass", "python"],
        ["run.rs", "def launch(x: int) -> int:\n    return x", "python"],
        ["run.lua", "export const launch = () => true;", "javascript"],
        ["run.cpp", "int main() { return 0; }", "cpp"],
        ["run.ts", "export const launch = () => true;", "typescript"],
        ["run", '{"example": "f(): number { return 1 }"}', undefined],
        ["run", 'export type Box<T> = { value: T };', "typescript"],
        ["run", 'export class Box { open() { return 1; } }', "javascript"],
        ["run", '{"description":"function f() {}"}', undefined],
        ["script", '"""\nA module\n~~~~~~~~\n"""\ndef main(): pass', "python"],
        ["script", 'exports.open = function() { return 12 }', "javascript"],
        ["script", 'function read(x) { return x["set-cookie"] }', "javascript"],
        ["script", '# Copyright\n\n"""\nNotes\n~~~~~\n"""\ndef parse(): pass', "python"],
        ["manual.txt", "Example\n~~~js\nfunction demo() {}\n~~~", undefined],
        ["run", "a".repeat(9000) + "\ndef later(): pass", undefined],
    ] as const) assert.equal(detectLanguage(path, source), expected, source.slice(0, 60));
});

test("detection skips private, binary and ignored files and invalidates cached non-code", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-detect-"));
    const open = () => new CodeIndex(dir, join(dir, ".latentcontext"));
    let index = open();
    try {
        const source = "def hidden():\n    return 17\n";
        for (const [name, data] of Object.entries({
            ".env": source, "file.key": source, "secret.pem": source, "bundle.min.js": source,
            "raw": source + "\0", "bytes": Buffer.concat([Buffer.from(source), Buffer.from([255])]),
            "sample": "prose\nThis is a guide.\n" + source, ".gitignore": "ignore.me\n", "ignore.me": source,
            "convert": "just a note", "change": "def original(): pass",
        })) writeFileSync(join(dir, name), data);
        await index.ready();
        assert.deepEqual([...index.files.keys()], ["change"]);
        index.close();
        writeFileSync(join(dir, "convert"), "export function converted() {return 1}");
        writeFileSync(join(dir, "change"), "not source anymore");
        index = open();
        await index.ready();
        assert.equal(index.files.get("convert")?.lang, "javascript");
        assert.ok(!index.defsByName.has("original"));
        assert.ok(!index.defsByName.has("hidden"));
    } finally {
        index.close();
        shutdownPool();
        rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 200});
    }
});

test("MCP uses the host project with no extension mappings, refreshes after edits and falls back to text", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-autonomous-"));
    const client = new Client({name: "autonomous-test", version: "1"});
    try {
        mkdirSync(join(dir, ".git"));
        writeFileSync(join(dir, "Start"), "#!/usr/bin/env python3\ndef launch():\n    return handle()");
        writeFileSync(join(dir, "flow.ts"), "def handle():\n    return 12");
        writeFileSync(join(dir, "docs.weird"), "deliver-to-moon\n");
        await client.connect(new StdioClientTransport({
            command: process.env.LC_BINARY || process.execPath,
            args: process.env.LC_BINARY ? [] : [resolve("src/index.ts")],
            cwd: dir,
        }));
        async function ask(query: string, mode = "lookup") {
            const result = await client.callTool({ name: "code_explore", arguments: {mode, query} });
            assert.ok(!result.isError, JSON.stringify(result.content));
            return (result.content as {text: string}[])[0].text;
        }
        assert.match(await ask("handle", "callers"), /Start:3/);
        assert.match(await ask("launch handle", "edit"), /flow\.ts[\s\S]*def handle/);
        assert.match(await ask("deliver-to-moon", "source"), /Literal text matches[\s\S]*docs.weird:1/);
        writeFileSync(join(dir, "flow.ts"), "pub fn migrated() {}");
        writeFileSync(join(dir, "docs.weird"), "function nowCode() {return 13}");
        for (let n = 0; n < 60; n++) {
            await Bun.sleep(50);
            if ((await ask("migrated nowCode", "edit")).includes("function nowCode") &&
                (await ask("migrated", "edit")).includes("pub fn migrated")) break;
        }
        assert.match(await ask("migrated", "edit"), /flow.ts[\s\S]*pub fn migrated/);
        assert.match(await ask("nowCode", "edit"), /docs.weird[\s\S]*function nowCode/);
        assert.match(await ask("handle", "edit"), /not found/);
    } finally {
        await client.close();
        await removeServerDirectory(dir);
    }
});

test("a cold exact batch includes disguised definitions and callers before the graph is ready", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-cold-"));
    const cache = join(dir, ".latentcontext");
    const open = () => new CodeIndex(dir, cache);
    let index = open();
    try {
        for (let i = 0; i < 600; i++) {
            writeFileSync(join(dir, "extra" + i + ".ts"), "export function extra" + i + "() { return 1 }");
        }
        writeFileSync(join(dir, "run"), "def launch():\n    return café()\n");
        writeFileSync(join(dir, "api.ts"), "#!/usr/bin/env python3\ndef café():\n    return 17\n");
        writeFileSync(join(dir, "jobs.odd"), "def retry():\n    return café()\n");
        writeFileSync(join(dir, "secret.key"), "def café(): pass");
        writeFileSync(join(dir, ".gitignore"), "private.py\n");
        writeFileSync(join(dir, "private.py"), "def café(): pass");
        const warmup = index.ready();
        const exact = index.readyFor(["café", "retry"]);
        assert.ok(index.building);
        await exact;
        const facts = () => ({
            defs: [...index.defsByName.get("café") ?? []].map(s => s.file.path),
            calls: [...index.refsByName.get("café") ?? []].map(r => r.from?.name).sort(),
        });
        const early = facts();
        assert.deepEqual(early, {defs: ["api.ts"], calls: ["launch", "retry"]});
        assert.ok(index.defsByName.has("retry"));
        await index.readyFor(["extra599"]);
        await warmup;
        assert.ok(!index.building);
        assert.equal(index.files.size, 603);
        assert.ok(index.defsByName.has("extra599"));
        assert.deepEqual(facts(), early);
        index.close();
        writeFileSync(join(dir, "api.ts"), "def replacement(): pass");
        index = open();
        await index.readyFor(["café"]);
        assert.ok(!index.defsByName.has("café"));
        assert.ok(index.defsByName.has("replacement"));
        assert.equal(index.files.size, 603);
    } finally {
        index.close();
        shutdownPool();
        await removeServerDirectory(dir);
    }
});

test("a cold miss waits for fuzzy matches from files outside the candidate set", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-cold-miss-"));
    const client = new Client({name: "cold-miss", version: "1"});
    try {
        for (let i = 0; i < 520; i++) {
            writeFileSync(join(dir, i + ".py"), "def accountTotal" + i + "(): pass\n");
        }
        await client.connect(new StdioClientTransport({
            command: process.env.LC_BINARY || process.execPath,
            args: process.env.LC_BINARY ? [] : [resolve("src/index.ts")],
            cwd: dir,
            env: { LATENTCONTEXT_CODE_ROOT: dir, LATENTCONTEXT_DATA_DIR: join(dir, ".latentcontext") },
        }));
        const response = await client.callTool({
            name: "code_explore", arguments: {mode: "lookup", query: "AccountTotal519"},
        });
        assert.ok(!response.isError, JSON.stringify(response.content));
        assert.equal((response.structuredContent as Record<string, unknown>).indexedFiles, 520);
        assert.equal((response.structuredContent as Record<string, unknown>).indexBuilding, undefined);
        assert.match((response.content as {text: string}[])[0].text, /accountTotal519/);
    } finally {
        await client.close();
        await removeServerDirectory(dir);
    }
});

test("a rescan watches directories that become visible after an ignore change", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-unignore-"));
    const index = new CodeIndex(dir, join(dir, ".latentcontext"));
    try {
        mkdirSync(join(dir, "lib"));
        const file = join(dir, "lib", "run.py");
        writeFileSync(file, "def original(): pass");
        writeFileSync(join(dir, ".gitignore"), "lib/\n");
        await index.ready();
        assert.equal(index.files.size, 0);
        async function waitFor(name: string) {
            for (let n = 0; n < 60; n++) {
                await Bun.sleep(50);
                await index.ready();
                if (index.defsByName.has(name)) return;
            }
            assert.fail("Missing definition after filesystem change: " + name);
        }
        writeFileSync(join(dir, ".gitignore"), "");
        await waitFor("original");
        writeFileSync(file, "def replacement(): pass");
        await waitFor("replacement");
        assert.ok(!index.defsByName.has("original"));
    } finally {
        index.close();
        shutdownPool();
        await removeServerDirectory(dir);
    }
});

test("priority bytes are reused only after a complete read of the scanned size", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-read-"));
    try {
        const original = "def café(): pass\n";
        writeFileSync(join(dir, "api"), original);
        writeFileSync(join(dir, "resized"), "def recovered(): pass\n");
        const entries = [
            {path: "api", size: Buffer.byteLength(original)},
            {path: "missing", size: 12},
            {path: "resized", size: 2},
        ];
        const {first, bytes, offsets} = await priorityPaths(dir, entries, ["café"]);
        assert.deepEqual(first, new Set(["api", "missing"]));
        writeFileSync(join(dir, "api"), "def updated(): pass\n");
        writeFileSync(join(dir, "missing"), "def created(): pass\n");
        const items = entries.map(file => ({...file, offset: offsets.get(file.path)}));
        const parsed = await parseFiles(dir, items, null, bytes);
        assert.deepEqual(parsed.map(f => f?.symbols[0][0]), ["café", "created", "recovered"]);
        assert.equal((await parseFiles(dir, items, null))[0]?.symbols[0][0], "updated");
    } finally {
        shutdownPool();
        await removeServerDirectory(dir);
    }
});
