import { test } from "bun:test";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { suffix } from "bun:ffi";
import { nativeBatch } from "../src/code-native.js";
import { parseSource, probeSource } from "../src/code-parser.js";
import type { LanguageId } from "../src/code-languages.js";
import { CodeIndex } from "../src/code-index.js";
import { shutdownPool } from "../src/code-pool.js";
import { explore } from "../src/code-explore.js";
import { countTokens } from "../src/token-counter.js";

const fixtures: Record<LanguageId, string> = {
    typescript: "function target(): number { return 3; }",
    tsx: "function target(){return <aside/>}",
    javascript: "function target(){return 1}",
    python: "def target():\n    return 1",
    rust: "pub fn target() {}",
    go: "package shop\nfunc target() {}\n",
    java: "class Shop { void target() {} }",
    csharp: "class Shop { public void target() {} }",
    c: "int target(void) {return 1;}",
    cpp: "int target(){return 1;}",
    ruby: "def target\n  1\nend",
    php: "<?php function target() {}",
    bash: "target() { echo hello; }",
    powershell: "function target { return 1 }",
    kotlin: "fun target() {}",
    scala: "object Shop { def target(): Int = 1 }",
    lua: "function target() return 1 end",
    zig: "pub fn target() void {}",
    elixir: "defmodule Shop do\n def target(), do: 1\nend",
};
for (const [lang, text] of Object.entries(fixtures)) {
    test(`index ${lang} definitions`, async () => {
        const parsed = await parseSource(lang as LanguageId, text);
        assert.ok(parsed.symbols.some(([name]) => name === "target"), JSON.stringify(parsed.symbols));
    });
}

test("exact symbol lookup handles collisions, cache reload, source budgets and missing names", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-navigation-"));
    const open = () => new CodeIndex(dir, join(dir, ".latentcontext"));
    let index = open();
    try {
        writeFileSync(join(dir, "a.ts"), "class A { price() {return 2;} }\nclass B { price(){return 4;} }");
        writeFileSync(join(dir, "b.ts"), 'function priceOrder(){\n' + '  console.log("🚀 <|endoftext|>");\n'.repeat(120) + '}');
        await index.ready();
        index.close();
        index = open();
        await index.ready();
        const options = { maxFiles: 3, tokenBudget: 500 };
        const single = explore([index], "A.price", { ...options, mode: "lookup" });
        assert.deepEqual(single.symbols.map(s => s.name), ["A.price"]);
        assert.equal(explore([index], "price", options).symbols.length, 2);
        const large = explore([index], "priceOrder", options);
        assert.ok(countTokens(large.text) <= 500);
        assert.match(large.text, /truncated/);
        assert.match(explore([index], "xyzAbsent", options).text, /No symbols/);
    } finally {
        index.close();
        shutdownPool();
        rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
    }
});

test("every bundled grammar can index an unfamiliar suffix from source alone", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-infer-"));
    const index = new CodeIndex(dir, join(dir, ".latentcontext"));
    try {
        for (const [i, text] of Object.values(fixtures).entries()) {
            writeFileSync(join(dir, "unit" + i + ".unmapped"), text);
        }
        await index.ready();
        for (const [i, lang] of Object.keys(fixtures).entries()) {
            const file = index.files.get("unit" + i + ".unmapped");
            assert.equal(file?.lang, lang, lang);
            assert.ok(file.symbols.some(s => s.name === "target"), lang);
        }
    } finally {
        index.close();
        shutdownPool();
        rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 200});
    }
});

test("exact results put implementations ahead of type declarations independent of insertion order", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-order-"));
    const index = new CodeIndex(dir, join(dir, ".latentcontext"));
    try {
        writeFileSync(join(dir, "a.d.ts"), "export declare function format(code: string): string;");
        writeFileSync(join(dir, "b.js"), "export function format(code) { return code.trim() }");
        writeFileSync(join(dir, "c.js"), "export function format(code) { return code }");
        await index.ready();
        const defs = index.defsByName.get("format")!;
        for (const order of [[...defs], [...defs].reverse()]) {
            index.defsByName.set("format", new Set(order));
            const result = explore([index], "format", { mode: "lookup", maxFiles: 3, tokenBudget: 500 });
            assert.deepEqual(result.symbols.map(s => s.file), ["b.js", "c.js", "a.d.ts"]);
        }
    } finally {
        index.close();
        shutdownPool();
        rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 200});
    }
});

const parserLibrary = resolve("dist/native/latent-parser." + suffix);
const nativeTest = test.skipIf(!existsSync(parserLibrary) && process.env.LC_REQUIRE_NATIVE !== "1");

nativeTest("all native query tables reproduce WebAssembly declarations, references and ranges", async () => {
    const batch = nativeBatch(parserLibrary);
    assert.ok(batch, "Unable to load native parser for this platform");
    try {
        const cases: Array<[LanguageId, string]> = [
            ...Object.entries(fixtures) as Array<[LanguageId, string]>,
            ["javascript", "/* 🚀 */ function café() {\r\n  return other('你好');\r\n}\r\n"],
            ["python", "class Crème:\n    def run(self):\n        return helper('🦀')\n"],
            ["javascript", "declare function run(this: { flag: boolean, value: string }):\n Promise<Array<run>>\n"],
            ["typescript", "export function unfinished(x: number) { return calculate(x + "],
            ["ruby", "class Café\n def greet\n  Target.new(1)\n  Ignore.other(2)\n end\nend"],
            ["ruby", "Target.new(1)\nIgnore.other(2)"],
            ["elixir", "defmodule Hello do\n def hi(x), do: call(x)\n defp bye, do: hi(3)\nend"],
            ["elixir", "defmodule Hello do\n def hi(x), do: call(x, \"📚\")\nend"],
            ["tsx", "const Component = () => <div>{hello()}</div>;"],
        ];
        for (const [lang, text] of cases) {
            assert.ok(batch.parse(lang, text, true), lang + " silently fell back");
            const reference = await probeSource(lang, text);
            assert.deepEqual(await probeSource(lang, text, true, batch), reference, lang);
        }
    } finally {
        batch.close();
    }
});

nativeTest("invalid detection resets parser state and wide results grow without silent truncation", async () => {
    const batch = nativeBatch(parserLibrary);
    assert.ok(batch);
    try {
        const prose = "This is a Python example.\n\n" + "def sample(:\n    ...\n".repeat(300);
        const invalid = batch.parse("python", prose, false);
        assert.equal(invalid?.valid, false);
        assert.deepEqual([...(invalid?.matches ?? [])], []);
        const valid = "def clean():\n    return okay()\n";
        assert.deepEqual(await probeSource("python", valid, false, batch), await probeSource("python", valid));
        const source = "function main(){\n" + "  invoke();\n".repeat(5000) + "}\n";
        assert.ok(batch.parse("javascript", source, true));
        const parsed = await probeSource("javascript", source, true, batch);
        assert.equal(parsed?.parsed.refs.length, 5000);
        assert.deepEqual(parsed, await probeSource("javascript", source));
    } finally {
        batch.close();
    }
});

nativeTest("streamed references preserve offsets, match order and grouped captures", async () => {
    const batch = nativeBatch(parserLibrary);
    assert.ok(batch);
    try {
        const source = "/* 🚀 */ import {read as fetch} from 'api'\r\n"
            + "class Store { load(n: number) { return fetch(n) + this.count(n) } }\r\n"
            + "function run(s: Store) { return s.load(1) }\r\n";
        const original = batch.parse("typescript", source, true);
        assert.ok(original);
        const groups = [...original.matches];
        const expected = groups.filter(g => g.length === 1 && g[0].name.startsWith("ref."));
        const streamed: [string, number, number, number][] = [];
        const result = batch.parse("typescript", source, true, (kind, start, end, row) => {
            streamed.push([kind, start, end, row]);
        });
        assert.ok(result);
        assert.deepEqual([...result.matches], groups.filter(group => !expected.includes(group)));
        assert.ok(streamed.length > 0);
        assert.deepEqual(streamed, expected.map(([c]) => [c.name.slice(4), c.startIndex, c.endIndex, c.startRow]));
        assert.deepEqual(await probeSource("typescript", source, true, batch), await probeSource("typescript", source));
    } finally {
        batch.close();
    }
});
