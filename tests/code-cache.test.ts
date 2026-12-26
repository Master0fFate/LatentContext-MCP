import { test } from "bun:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, statSync, utimesSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { isSnapshot, readSnapshot } from "../src/code-cache.js";
import { explore, referencesTo } from "../src/code-explore.js";
import { CodeIndex } from "../src/code-index.js";
import { shutdownPool } from "../src/code-pool.js";
import { removeServerDirectory } from "./cleanup.js";

async function fixture(check: (dir: string, open: () => Promise<CodeIndex>, snapshot: () => string) => Promise<void>) {
    const dir = mkdtempSync(join(tmpdir(), "lc-cache-"));
    const cache = join(dir, ".latentcontext");
    let active: CodeIndex | undefined;
    async function open() {
        active?.close();
        active = new CodeIndex(dir, cache);
        await active.ready();
        return active;
    }
    try {
        await check(dir, open, () => {
            const files = readdirSync(cache);
            assert.equal(files.length, 1);
            assert.match(files[0], /\.bin$/);
            return join(cache, files[0]);
        });
    } finally {
        active?.close();
        shutdownPool();
        await removeServerDirectory(dir);
    }
}

test("saved lookup tables preserve ranked results, caller identities and qualified names", () =>
    fixture(async (dir, open, snapshot) => {
        writeFileSync(join(dir, "api.py"), "class Orders:\n    def computeTotal(self):\n        return amountDue()\n");
        writeFileSync(join(dir, "billing"), "def amountDue():\n    return 42\n");
        writeFileSync(join(dir, "more.py"), "def retry():\n    return amountDue()\namountDue()\n");
        const answers = (index: CodeIndex) => {
            const ask = (query: string, mode: "callers" | "lookup" | "edit" | "source") =>
                explore([index], query, {mode, maxFiles: 5, tokenBudget: 2048});
            return [
                ask("Orders.computeTotal", "lookup"), ask("amountDue", "callers"), ask("computeTotal", "source"),
                ask("amountDue retry", "edit"), ask("comput", "lookup"), ask("mount", "lookup"),
            ];
        };
        const fresh = await open();
        const expected = answers(fresh);
        assert.match(expected[1].text, /Orders.computeTotal/);
        assert.match(expected[4].text, /computeTotal/);
        const restored = await open();
        const saved = readFileSync(snapshot());
        assert.ok(isSnapshot(saved));
        // Start on the reverse index. Forward edges must lead to the exact
        // same objects regardless of which side was opened first.
        const refs = restored.refsByName.get("amountDue")!;
        assert.equal(refs.size, 3);
        for (const ref of refs) {
            assert.equal(ref.file.refs[ref.ordinal], ref);
            if (ref.from) assert.ok(ref.from.calls.includes(ref));
        }
        const target = [...restored.defsByName.get("amountDue")!][0];
        assert.equal(referencesTo(target).length, 3);
        assert.deepEqual(answers(restored), expected);
        restored.close();
        assert.deepEqual(readFileSync(snapshot()), saved);
    }));

test("offline renames, removals, ignore changes and new source survive a second save", () =>
    fixture(async (dir, open) => {
        const write = (name: string, text: string) => writeFileSync(join(dir, name), text);
        const rules = ["*.tmp", "*.bak", "drafts/", "*.log", "build/", "old*", ".test", "cache/", "*.other"];
        write("rates.py", "def taxRate(): return 4\n");
        write("client.py", "def checkout(): return taxRate()\n");
        write("demo.py", "def demo(): return taxRate()\n");
        write("delete.py", "def undo(): return taxRate()\n");
        write("new.odd", "ordinary words\n");
        write("private.pem", "def hidden(): return taxRate()\n");
        write("still.js", "function retainedOnly(){ return independentCall() }");
        mkdirSync(join(dir, "nested"));
        write("nested/sample.py", "def unignored(): return taxRate()\n");
        write(".gitignore", [...rules, "nested/*"].join("\n"));
        const first = await open();
        assert.equal(first.refsByName.get("taxRate")!.size, 3);
        assert.ok(!first.defsByName.has("unignored"));
        first.close();
        renameSync(join(dir, "client.py"), join(dir, "cart.py"));
        rmSync(join(dir, "delete.py"));
        write(".gitignore", [...rules, "demo.py", "nested/*", "!nested/sample.py"].join("\n"));
        write("new.odd", "def introduced(): return taxRate()\n");
        const second = await open();
        assert.deepEqual([...second.refsByName.get("taxRate")!].map(r => r.file.path).sort(),
            ["cart.py", "nested/sample.py", "new.odd"]);
        // Do not query retainedOnly before the next save. Its old posting list
        // must be remapped as other files change positions.
        const third = await open();
        assert.deepEqual([...third.refsByName.get("taxRate")!].map(r => r.from?.name).sort(),
            ["checkout", "introduced", "unignored"]);
        for (const key of ["demo", "undo", "hidden"]) assert.ok(!third.defsByName.has(key));
        assert.ok(!third.defsByWord.has("undo"));
        const retained = [...third.defsByName.get("retainedOnly")!][0];
        assert.equal(retained.file.path, "still.js");
        assert.ok(third.defsByWord.get("retained")!.has(retained));
        assert.ok(third.refsByName.get("independentCall")!.has(retained.calls[0]));
    }));

test("a truncated, damaged or foreign snapshot falls back to a complete scan", () =>
    fixture(async (dir, open, snapshot) => {
        writeFileSync(join(dir, "api.py"), "def real(): return 1\n");
        (await open()).close();
        const path = snapshot();
        const good = readFileSync(path);
        const damaged = Buffer.from(good);
        damaged[damaged.length - 1] ^= 1;
        for (const bad of [good.subarray(0, 4), good.subarray(0, good.length - 1), damaged, Buffer.from("older cache")]) {
            writeFileSync(path, bad);
            const index = await open();
            assert.equal(index.symbolCount, 1);
            assert.ok(index.defsByName.has("real"));
            index.close();
            assert.equal(readSnapshot(readFileSync(path)).root, dir);
        }
    }));

test("a same-size rewrite with preserved mtime invalidates a snapshot when ctime changes", () =>
    fixture(async (dir, open) => {
        const path = join(dir, "job.py");
        const date = new Date("2024-01-01T00:00:00Z");
        writeFileSync(path, "def first(): pass\n");
        utimesSync(path, date, date);
        const before = statSync(path);
        (await open()).close();
        writeFileSync(path, "def later(): pass\n");
        utimesSync(path, date, date);
        const after = statSync(path);
        assert.equal(after.mtimeMs, before.mtimeMs);
        assert.equal(after.size, before.size);
        // Some filesystems report a creation timestamp for ctime.
        if (after.ctimeMs === before.ctimeMs) return;
        const updated = await open();
        assert.ok(!updated.defsByName.has("first"));
        assert.ok(updated.defsByName.has("later"));
    }));

test("exact lookup caps duplicates consistently before and after restart", () =>
    fixture(async (dir, open) => {
        for (let n = 62; n >= 0; n--) {
            writeFileSync(join(dir, `file-${String(n).padStart(2, "0")}.ts`), "export function repeated() { return 0 }\n");
        }
        for (let round = 0; round < 2; round++) {
            const index = await open();
            const lookup = (query: string, maxFiles = 64) =>
                explore([index], query, {mode: "lookup", maxFiles, tokenBudget: 4096});
            const result = lookup("repeated");
            assert.equal(result.symbols.length, 60);
            assert.equal(result.symbols[0].file, "file-00.ts");
            assert.equal(result.symbols[59].file, "file-59.ts");
            assert.match(result.text, /\+3 other matches/);
            assert.deepEqual(result, lookup("repeated, repeated"));
            assert.match(lookup("repeated", 2).text, /\+61 other matches/);
        }
    }));
