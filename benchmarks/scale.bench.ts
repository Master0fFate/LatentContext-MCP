import { measure } from "./measure.js";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CONFIG_FILE_NAME, DATA_DIR_ENV, resetConfig } from "../src/config.js";
import { assembleContext } from "../src/context-assembler.js";
import { closeDatabase, initDatabase, insertSummary, withDatabaseTransaction } from "../src/database.js";
import { storeMemory } from "../src/memory-manager.js";
import { endCurrentSession, startSession } from "../src/session.js";
import { addVectorDirect, searchVectorsByEmbedding } from "../src/vector-store.js";
import { countTokens } from "../src/token-counter.js";

const dir = mkdtempSync(join(tmpdir(), "latent-scale-"));
process.env[DATA_DIR_ENV] = dir;
writeFileSync(join(dir, CONFIG_FILE_NAME), JSON.stringify({ embedding: { provider: "none" } }));
resetConfig();

async function measureWarm(name: string, runs: number, fn: (i: number) => unknown) {
    await fn(-1);
    await measure(name, runs, fn);
}

try {
    await initDatabase();
    const { sessionId } = await startSession();
    function populate(start: number, end: number) {
        withDatabaseTransaction(() => {
            for (let i = start; i < end; i++) {
                const content = `deployment rollback checkpoint-${i} owner-${i} verification-${i}`;
                insertSummary({ id: String(i), content, tier: 1, token_count: countTokens(content),
                    session_id: sessionId, source_ids: "[]", metadata: JSON.stringify({ confidence: i % 1000 ? 0.5 : 1 }) });
            }
        });
    }
    populate(0, 10_000);
    await measureWarm("dense-10k", 5, async () => {
        const r = await assembleContext("deployment", 128);
        assert.equal(r.candidatesConsidered, 10_000);
        assert.ok(r.totalTokens <= 128 && r.candidatesSelected > 0);
    });
    populate(10_000, 100_000);
    await measureWarm("filtered-100k", 10, async () => {
        const r = await assembleContext("rollback", 128, { minConfidence: 0.9 });
        assert.equal(r.candidatesConsidered, 100);
        assert.ok(r.totalTokens <= 128 && r.candidatesSelected > 0);
    });
    await measureWarm("store-summary-100k", 30, i => storeMemory(`Release note number ${i} for the dashboard rollout`, "summary"));
    const vector = (i: number) => Array.from({ length: 384 }, (_, j) => Math.sin(i + j * 0.7));
    withDatabaseTransaction(() => {
        for (let i = 0; i < 10_000; i++) addVectorDirect(vector(i), "fixture", String(i), "summary");
    });
    await measureWarm("precomputed-vector-10k", 20, i => {
        const hits = searchVectorsByEmbedding(vector(i + 1), 20);
        assert.equal(hits.length, 20);
        assert.ok(hits[0].similarity > 0.999);
    });
} finally {
    endCurrentSession();
    closeDatabase();
    rmSync(dir, { recursive: true, force: true });
}
