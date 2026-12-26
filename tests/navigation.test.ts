import { test } from "bun:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { parseSource } from "../src/code-parser.js";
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
