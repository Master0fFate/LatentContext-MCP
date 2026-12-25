import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "bun:test";
import { CONFIG_FILE_NAME, DATA_DIR_ENV, resetConfig } from "../src/config.js";
import {
    closeDatabase,
    getSessionById,
    insertSession,
    insertSummary,
    getSummariesByTierAndSession,
    getVectorCount,
    initDatabase,
} from "../src/database.js";
import {
    archiveWorkingMemory,
    clearAllWorkingMemory,
    compressMemory,
    forgetMemory,
    storeMemory,
} from "../src/memory-manager.js";
import {
    endCurrentSession,
    endCurrentSessionWithArchive,
    getCurrentSessionIdOrNull,
    startSession,
} from "../src/session.js";
import { addVectorDirect, searchVectorsByEmbedding } from "../src/vector-store.js";

const originalDataDir = process.env[DATA_DIR_ENV];

function useTemporaryStorage(): string {
    const dataDir = mkdtempSync(join(tmpdir(), "latentcontext-persistence-"));
    writeFileSync(
        join(dataDir, CONFIG_FILE_NAME),
        JSON.stringify({ embedding: { provider: "none" } })
    );
    process.env[DATA_DIR_ENV] = dataDir;
    resetConfig();
    return dataDir;
}

function restoreStorage(dataDir: string): void {
    clearAllWorkingMemory();
    closeDatabase();
    resetConfig();
    if (originalDataDir === undefined) delete process.env[DATA_DIR_ENV];
    else process.env[DATA_DIR_ENV] = originalDataDir;
    rmSync(dataDir, { recursive: true, force: true });
}

test("Tier 0 checkpoints flush, recover after reopen, and forget removes cached vectors", async () => {
    const dataDir = useTemporaryStorage();
    try {
        await initDatabase();
        const started = await startSession();
        const content = "The persisted event checkpoint records shutdown recovery details and keeps database vectors synchronized after a memory is forgotten.";
        const stored = await storeMemory(content, "event", 0.8);

        assert.equal(getSummariesByTierAndSession(0, started.sessionId).length, 1);
        assert.equal(getVectorCount(), 1);
        assert.equal(searchVectorsByEmbedding(new Array(384).fill(0)).length, 1);

        // Simulate the durable portion of a process restart. The event must
        // remain in SQLite independently of its in-memory working cache.
        endCurrentSession();
        closeDatabase();
        clearAllWorkingMemory();
        await initDatabase();
        assert.equal(getSummariesByTierAndSession(0, started.sessionId).length, 1);
        assert.equal(getVectorCount(), 1);
        assert.equal(searchVectorsByEmbedding(new Array(384).fill(0)).length, 1);

        const corrected = "The corrected event checkpoint updates vector content before the lifecycle state can be retrieved again after persistence recovery.";
        assert.match(await forgetMemory(stored.memoryId, "correct", corrected), /^Corrected working memory entry/);
        assert.equal(getSummariesByTierAndSession(0, started.sessionId)[0].content, corrected);
        assert.equal(searchVectorsByEmbedding(new Array(384).fill(0))[0].contentPreview, corrected);

        assert.match(await forgetMemory(stored.memoryId, "delete"), /^Deleted working memory entry/);
        assert.equal(getSummariesByTierAndSession(0, started.sessionId).length, 0);
        assert.equal(getVectorCount(), 0);
        assert.equal(searchVectorsByEmbedding(new Array(384).fill(0)).length, 0);
    } finally {
        restoreStorage(dataDir);
    }
});

test("summary mutations checkpoint content and vector confidence together", async () => {
    const dataDir = useTemporaryStorage();
    try {
        await initDatabase();
        await startSession();
        const stored = await storeMemory(
            "The durable summary records the release recovery policy, including the required database checkpoint and vector cache replacement steps.",
            "summary",
            0.7
        );

        closeDatabase();
        await initDatabase();
        assert.equal(getSummariesByTierAndSession(1, stored.sessionId!).length, 1);
        assert.equal(getVectorCount(), 1);

        assert.match(await forgetMemory(stored.memoryId, "deprecate"), /^Deprecated memory/);
        const deprecated = getSummariesByTierAndSession(1, stored.sessionId!)[0];
        assert.match(deprecated.content, /^\[DEPRECATED\]/);
        const vector = searchVectorsByEmbedding(new Array(384).fill(0))[0];
        assert.match(vector.contentPreview, /^\[DEPRECATED\]/);
        assert.equal(vector.confidence, 0.1);

        assert.match(await forgetMemory(stored.memoryId, "delete"), /^Deleted memory/);
        assert.equal(getSummariesByTierAndSession(1, stored.sessionId!).length, 0);
        assert.equal(getVectorCount(), 0);
        endCurrentSession();
    } finally {
        restoreStorage(dataDir);
    }
});

test("startup recovers an orphaned active session from its durable Tier 0 checkpoint", async () => {
    const dataDir = useTemporaryStorage();
    const orphanId = "orphaned-session";
    const content = "The orphaned lifecycle event was checkpointed before an unexpected process exit and must be archived during startup recovery.";
    try {
        await initDatabase();
        insertSession({
            id: orphanId,
            started_at: new Date().toISOString(),
            ended_at: null,
            metadata: "{}",
        });
        insertSummary({
            id: "orphaned-event",
            tier: 0,
            content,
            token_count: 20,
            session_id: orphanId,
            source_ids: "[]",
            metadata: JSON.stringify({ type: "event", confidence: 1 }),
        });
        addVectorDirect(new Array(384).fill(0), content, "orphaned-event", "event");

        // Simulate a new process: only the SQLite image survives, while the
        // module-level lifecycle and working-memory caches are empty.
        closeDatabase();
        await initDatabase();
        const recovered = await startSession(archiveWorkingMemory);

        assert.equal(recovered.previousSessionId, orphanId);
        assert.equal(recovered.previousSessionArchived, true);
        assert.equal(getSessionById(orphanId)?.ended_at === null, false);
        assert.equal(getSummariesByTierAndSession(0, orphanId).length, 0);
        assert.equal(getSummariesByTierAndSession(1, orphanId).length, 1);
        assert.equal(getVectorCount(), 1, "recovery replaces the old vector instead of duplicating it");
        endCurrentSession();
    } finally {
        restoreStorage(dataDir);
    }
});

test("session transitions archive durable Tier 0 and lifecycle failures remain retryable", async () => {
    const dataDir = useTemporaryStorage();
    try {
        await initDatabase();
        const first = await startSession();
        await storeMemory(
            "The first session contains a durable working event that must be archived before the lifecycle record is marked ended.",
            "event"
        );

        await assert.rejects(
            () => startSession(async () => { throw new Error("archive storage unavailable"); }),
            /archive storage unavailable/
        );
        assert.equal(getCurrentSessionIdOrNull(), first.sessionId);
        assert.equal(getSessionById(first.sessionId)?.ended_at, null);

        const second = await startSession(archiveWorkingMemory);
        assert.equal(getSessionById(first.sessionId)?.ended_at === null, false);
        assert.equal(getSummariesByTierAndSession(0, first.sessionId).length, 0);
        assert.equal(getSummariesByTierAndSession(1, first.sessionId).length, 1);
        assert.equal(getVectorCount(), 1, "the archive replaces, rather than leaks, Tier 0 vectors");
        assert.equal(getCurrentSessionIdOrNull(), second.sessionId);

        await storeMemory(
            "The second session event verifies shutdown archives its acknowledged state before closing the database checkpoint.",
            "event"
        );
        await compressMemory("working");
        // The archived predecessor is durable, but cannot be consolidated
        // into a current-session record and therefore cannot leak on retrieve.
        assert.match(await compressMemory("session"), /^Not enough Tier 1 summaries/);
        assert.equal(getSummariesByTierAndSession(1, first.sessionId).length, 1);
        assert.equal(getSummariesByTierAndSession(1, second.sessionId).length, 1);

        await endCurrentSessionWithArchive(archiveWorkingMemory);
        assert.equal(getSessionById(second.sessionId)?.ended_at === null, false);
        assert.equal(getSummariesByTierAndSession(0, second.sessionId).length, 0);
        assert.equal(getSummariesByTierAndSession(1, second.sessionId).length, 1);
    } finally {
        restoreStorage(dataDir);
    }
});

test("WAL reopens a legacy SQLite file and a failed nested write leaves no partial rows", async () => {
    const dir = useTemporaryStorage();
    try {
        const { Database: DatabaseSync } = await import("bun:sqlite");
        const legacy = new DatabaseSync(join(dir, "memory.db"));
        legacy.exec(`CREATE TABLE summaries (id TEXT PRIMARY KEY, tier INTEGER, content TEXT, token_count INTEGER,
            created_at TEXT, updated_at TEXT, session_id TEXT, source_ids TEXT, metadata TEXT);
            INSERT INTO summaries VALUES ('legacy',1,'note',1,'2026-01-01T00:00:00.000Z','','old','[]','bad-json');`);
        legacy.close();
        const db = await initDatabase();
        assert.equal(db.prepare<{ journal_mode: string }, []>("PRAGMA journal_mode").get()?.journal_mode, "wal");
        const { withDatabaseTransaction, getSummaryById, deleteSummary } = await import("../src/database.js");
        assert.throws(() => withDatabaseTransaction(() => {
            withDatabaseTransaction(() => deleteSummary("legacy"));
            throw new Error("abort");
        }), /abort/);
        closeDatabase();
        await initDatabase();
        assert.equal(getSummaryById("legacy")?.content, "note");
        const rows = getSummariesByTierAndSession(1, "old", {
            after: "2026-01-01T01:00:00+01:00", before: "2026-01-01T00:00:00Z",
            sourceTypes: ["summary"], minConfidence: 1,
        });
        assert.equal(rows.length, 1);
        assert.equal(getSummariesByTierAndSession(1, "old", { sourceTypes: ["fact"] }).length, 0);
    } finally {
        restoreStorage(dir);
    }
});

test("hybrid fallback, corrections and vector selection stay session-scoped", async () => {
    const dir = useTemporaryStorage();
    try {
        const { assembleContext } = await import("../src/context-assembler.js");
        const { getSessionEmbeddings, getAccessFrequency } = await import("../src/database.js");
        await initDatabase();
        await startSession();
        await storeMemory("old private note", "summary");
        const { sessionId } = await startSession();
        const current = await storeMemory("first scoped note", "summary");
        const other = await storeMemory("second separate topic", "summary");
        const hybrid = () => assembleContext("first", 500, undefined, "hybrid");
        const original = await hybrid();
        assert.equal(original.text, (await assembleContext("first", 500)).text);
        assert.equal(getAccessFrequency(current.memoryId), 2);
        assert.ok(!original.text.includes("private"));
        const ids = [...getSessionEmbeddings(sessionId, 384)].map(row => row.source_id);
        assert.deepEqual(ids.sort(), [current.memoryId, other.memoryId].sort());
        await forgetMemory(current.memoryId, "correct", "corrected destination");
        await forgetMemory(other.memoryId, "correct", "first revised topic");
        const revised = await hybrid();
        assert.ok(revised.text.indexOf("first revised") < revised.text.indexOf("corrected"));
        await forgetMemory(other.memoryId, "delete");
        assert.equal((await hybrid()).candidatesConsidered, 1);
    } finally {
        endCurrentSession();
        restoreStorage(dir);
    }
});

test("bounded vector search matches the full stable sort for ties and mismatched dimensions", async () => {
    const dir = useTemporaryStorage();
    try {
        await initDatabase();
        for (let i = 0; i < 140; i++) {
            addVectorDirect(i % 7 ? [i % 5, i % 3] : [1], "note", String(i), "summary");
        }
        for (const query of [[0, 0], [1, -2]]) {
            const all = searchVectorsByEmbedding(query, 140);
            assert.deepEqual(searchVectorsByEmbedding(query, 20), all.slice(0, 20));
        }
    } finally {
        restoreStorage(dir);
    }
});

test("accesses for a retrieval commit together or roll back together", async () => {
    const dir = useTemporaryStorage();
    try {
        const { assembleContext } = await import("../src/context-assembler.js");
        const db = await initDatabase();
        await startSession();
        await storeMemory("apples oranges pears", "summary");
        await storeMemory("coffee tea water", "summary");
        db.exec(`CREATE TEMP TRIGGER fail_second BEFORE INSERT ON access_log
            WHEN (SELECT count(*) FROM access_log) = 1
            BEGIN SELECT RAISE(ABORT, 'second write failed'); END;`);
        await assert.rejects(assembleContext("apples", 500), /second write failed/);
        const count = db.prepare<{ n: number }, []>("SELECT count(*) AS n FROM access_log");
        assert.equal(count.get()?.n, 0);
        db.exec("DROP TRIGGER fail_second");
        await assembleContext("apples", 500);
        assert.equal(count.get()?.n, 2);
    } finally {
        endCurrentSession();
        restoreStorage(dir);
    }
});
