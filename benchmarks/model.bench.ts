import { measure } from "./measure.js";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CONFIG_FILE_NAME, DATA_DIR_ENV, resetConfig } from "../src/config.js";
import { assembleContext } from "../src/context-assembler.js";
import { closeDatabase, initDatabase } from "../src/database.js";
import { embed, getEmbeddingError } from "../src/embeddings.js";
import { storeMemory } from "../src/memory-manager.js";
import { endCurrentSession, startSession } from "../src/session.js";

const dir = mkdtempSync(join(tmpdir(), "latent-model-"));
process.env[DATA_DIR_ENV] = dir;
writeFileSync(join(dir, CONFIG_FILE_NAME), JSON.stringify({
    embedding: { provider: "local", model: process.env.LATENTCONTEXT_BENCH_MODEL ?? "Xenova/all-MiniLM-L6-v2" }
}));
resetConfig();

try {
    await initDatabase();
    await startSession();
    const vector = await embed("car maintenance");
    assert.ok(vector.some(Boolean), getEmbeddingError() ?? "Model returned a zero vector");
    await storeMemory("The mechanic repaired the automobile engine and replaced all four tires yesterday.", "summary");
    await measure("model-store", 32, i => storeMemory(
        `Project-${i} completed task-${i} after the database rollout and checked incident-${i} with team-${i}.`, "summary"));
    const mode = process.argv.includes("--hybrid") ? "hybrid" : "lexical";
    const retrieve = () => assembleContext("car maintenance", 64, undefined, mode);
    const result = await retrieve();
    if (mode === "hybrid") assert.match(result.text, /automobile/);
    await measure("model-session-" + mode, 100, async () => {
        const r = await retrieve();
        assert.ok(r.totalTokens <= 64 && r.candidatesSelected > 0);
    });
} finally {
    endCurrentSession();
    closeDatabase();
    rmSync(dir, { recursive: true, force: true });
}
