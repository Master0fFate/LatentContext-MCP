import type { DatabaseSync, StatementSync } from "node:sqlite";
import { join } from "node:path";
import { ensureDataDir, getConfig } from "./config.js";

export type SqlParam = number | string | Uint8Array | null;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface EntityRow {
    id: string;
    label: string;
    entity_type: string;
    properties: string; // JSON
    created_at: string;
    updated_at: string;
    confidence: number;
    source_summary_id: string | null;
}

export interface RelationRow {
    id: string;
    subject_id: string;
    predicate: string;
    object_id: string;
    properties: string; // JSON
    temporal_start: string | null;
    temporal_end: string | null;
    confidence: number;
    source_summary_id: string | null;
}

export interface SummaryRow {
    id: string;
    tier: number;
    content: string;
    token_count: number;
    created_at: string;
    updated_at: string;
    session_id: string | null;
    source_ids: string; // JSON array
    metadata: string; // JSON
}

export interface VectorRow {
    id: string;
    source_id: string;
    source_type: string;
    content_preview: string;
    embedding: Uint8Array;
    dimensions: number;
    metadata: string; // JSON
    created_at: string;
    confidence: number;
}

export interface AccessLogRow {
    id: number;
    memory_id: string;
    memory_type: string;
    accessed_at: string;
}

export interface SessionRow {
    id: string;
    started_at: string;
    ended_at: string | null;
    metadata: string; // JSON
}

export interface ReviewRow {
    id: string;
    root: string;
    profile: string | null;
    created_at: string;
    updated_at: string;
}

export interface ReviewSummaryRow extends ReviewRow {
    total: number;
    validated: number;
}

export interface ReviewStepRow {
    step: number;
    description: string;
    status: string;
    chunks: number;
    last_verdict: string | null;
    last_findings: string | null;
}

export interface ReviewChunkInput {
    reviewId: string;
    step: number;
    file: string;
    verdict: string;
    findings: string;
    stepStatus: string;
}

// ---------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------

const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    entity_type TEXT NOT NULL DEFAULT 'unknown',
    properties TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    source_summary_id TEXT
);

CREATE TABLE IF NOT EXISTS relations (
    id TEXT PRIMARY KEY,
    subject_id TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_id TEXT NOT NULL,
    properties TEXT NOT NULL DEFAULT '{}',
    temporal_start TEXT,
    temporal_end TEXT,
    confidence REAL NOT NULL DEFAULT 1.0,
    source_summary_id TEXT
);

CREATE TABLE IF NOT EXISTS summaries (
    id TEXT PRIMARY KEY,
    tier INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    session_id TEXT,
    source_ids TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS vectors (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'raw',
    content_preview TEXT NOT NULL DEFAULT '',
    embedding BLOB NOT NULL,
    dimensions INTEGER NOT NULL DEFAULT 384,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    accessed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    root TEXT NOT NULL,
    profile TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_steps (
    review_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    PRIMARY KEY (review_id, step)
);

CREATE TABLE IF NOT EXISTS review_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    file TEXT NOT NULL,
    verdict TEXT NOT NULL,
    findings TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
`;

// Match the retrieval defaults for malformed or legacy metadata.
const CONFIDENCE = `CASE WHEN json_valid(metadata) THEN
    CASE WHEN json_type(metadata, '$.confidence') IN ('real','integer')
         THEN json_extract(metadata, '$.confidence') ELSE 1 END ELSE 1 END`;

const INDEXES_SQL = `
CREATE INDEX IF NOT EXISTS idx_entities_label ON entities(label);
CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject_id);
CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object_id);
CREATE INDEX IF NOT EXISTS idx_relations_predicate ON relations(predicate);
CREATE INDEX IF NOT EXISTS idx_summaries_tier ON summaries(tier);
CREATE INDEX IF NOT EXISTS idx_summaries_session ON summaries(session_id);
CREATE INDEX IF NOT EXISTS idx_session_time ON summaries(session_id, tier, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_session_confidence ON summaries(session_id, tier, ${CONFIDENCE});
CREATE INDEX IF NOT EXISTS idx_vectors_source ON vectors(source_id);
CREATE INDEX IF NOT EXISTS idx_vectors_source_type ON vectors(source_type);
CREATE INDEX IF NOT EXISTS idx_access_log_memory ON access_log(memory_id);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);
CREATE INDEX IF NOT EXISTS idx_reviews_updated ON reviews(updated_at);
CREATE INDEX IF NOT EXISTS idx_review_chunks_step ON review_chunks(review_id, step);
`;

// ---------------------------------------------------------------------------
// Database singleton
// ---------------------------------------------------------------------------

let database: DatabaseSync | undefined;
let transactionDepth = 0;
const statements = new Map<string, StatementSync>();

export async function initDatabase(): Promise<DatabaseSync> {
    // Defer Node's experimental SQLite diagnostic until stdio capture is active.
    const { DatabaseSync } = await import("node:sqlite");
    if (database) return database;
    const { dataDir, sqliteFile } = getConfig().storage;
    ensureDataDir(dataDir);
    const db = new DatabaseSync(join(dataDir, sqliteFile));
    try {
        db.exec("PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;");
        db.exec(`BEGIN IMMEDIATE; ${SCHEMA_SQL} ${INDEXES_SQL} COMMIT;`);
        database = db;
        return db;
    } catch (error) {
        db.close();
        throw error;
    }
}

export function getDb(): DatabaseSync {
    if (!database) throw new Error("Database not initialized. Call initDatabase() first.");
    return database;
}

/** All nested operations share the outer atomic commit. */
export function withDatabaseTransaction<T>(operation: () => T): T {
    const db = getDb();
    if (transactionDepth) return operation();
    db.exec("BEGIN IMMEDIATE");
    transactionDepth++;
    try {
        const result = operation();
        db.exec("COMMIT");
        return result;
    } catch (error) {
        try {
            db.exec("ROLLBACK");
        } catch {
            // SQLite may have rolled back automatically. Preserve the first error.
        }
        throw error;
    } finally {
        transactionDepth--;
    }
}

export function closeDatabase(): void {
    statements.clear();
    database?.close();
    database = undefined;
}

function statement(sql: string): StatementSync {
    let stmt = statements.get(sql);
    if (!stmt) {
        stmt = getDb().prepare(sql);
        statements.set(sql, stmt);
    }
    return stmt;
}

function queryAll<T>(sql: string, params: SqlParam[] = []): T[] {
    return statement(sql).all(...params) as T[];
}

function queryOne<T>(sql: string, params: SqlParam[] = []): T | undefined {
    return statement(sql).get(...params) as T | undefined;
}

function runSql(sql: string, params: SqlParam[] = []): void {
    statement(sql).run(...params);
}

function now(): string {
    return new Date().toISOString();
}

// ---------------------------------------------------------------------------
// Entity operations
// ---------------------------------------------------------------------------

export function insertEntity(entity: Omit<EntityRow, "created_at" | "updated_at">): EntityRow {
    const ts = now();
    runSql(
        `INSERT INTO entities (id, label, entity_type, properties, created_at, updated_at, confidence, source_summary_id)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
        [
            entity.id,
            entity.label,
            entity.entity_type,
            entity.properties,
            ts,
            ts,
            entity.confidence,
            entity.source_summary_id ?? null,
        ]
    );
    return { ...entity, created_at: ts, updated_at: ts };
}

export function upsertEntity(
    id: string,
    label: string,
    entityType: string,
    properties: Record<string, unknown>,
    confidence: number = 1.0,
    sourceSummaryId: string | null = null
): EntityRow {
    const ts = now();
    const propsJson = JSON.stringify(properties);

    const existing = getEntityById(id);

    if (existing) {
        runSql(
            `UPDATE entities SET label = ?, entity_type = ?, properties = ?, updated_at = ?, confidence = ?, source_summary_id = ?
       WHERE id = ?`,
            [label, entityType, propsJson, ts, confidence, sourceSummaryId, id]
        );
        return {
            ...existing,
            label,
            entity_type: entityType,
            properties: propsJson,
            updated_at: ts,
            confidence,
            source_summary_id: sourceSummaryId,
        };
    }

    return insertEntity({
        id,
        label,
        entity_type: entityType,
        properties: propsJson,
        confidence,
        source_summary_id: sourceSummaryId,
    });
}

export function getEntityById(id: string): EntityRow | undefined {
    return queryOne<EntityRow>("SELECT * FROM entities WHERE id = ?", [id]);
}

export function getEntityByLabel(label: string): EntityRow | undefined {
    return queryOne<EntityRow>(
        "SELECT * FROM entities WHERE label = ? COLLATE NOCASE",
        [label]
    );
}

export function searchEntities(query: string): EntityRow[] {
    return queryAll<EntityRow>(
        "SELECT * FROM entities WHERE label LIKE ? COLLATE NOCASE ORDER BY confidence DESC",
        [`%${query}%`]
    );
}

export function getAllEntities(): EntityRow[] {
    return queryAll<EntityRow>("SELECT * FROM entities ORDER BY updated_at DESC");
}

export function deleteEntity(id: string): void {
    runSql("DELETE FROM entities WHERE id = ?", [id]);
}

export function getEntityCount(): number {
    const row = queryOne<{ "COUNT(*)": number }>("SELECT COUNT(*) FROM entities");
    return row ? row["COUNT(*)"] : 0;
}

// ---------------------------------------------------------------------------
// Relation operations
// ---------------------------------------------------------------------------

export function insertRelation(relation: RelationRow): void {
    runSql(
        `INSERT INTO relations (id, subject_id, predicate, object_id, properties, temporal_start, temporal_end, confidence, source_summary_id)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
            relation.id,
            relation.subject_id,
            relation.predicate,
            relation.object_id,
            relation.properties,
            relation.temporal_start ?? null,
            relation.temporal_end ?? null,
            relation.confidence,
            relation.source_summary_id ?? null,
        ]
    );
}

export function upsertRelation(
    id: string,
    subjectId: string,
    predicate: string,
    objectId: string,
    properties: Record<string, unknown> = {},
    confidence: number = 1.0,
    temporalStart: string | null = null,
    temporalEnd: string | null = null,
    sourceSummaryId: string | null = null
): void {
    const propsJson = JSON.stringify(properties);
    const ts = now();

    // Check for existing relation with same subject-predicate
    const existing = queryOne<RelationRow>(
        "SELECT * FROM relations WHERE subject_id = ? AND predicate = ? AND temporal_end IS NULL",
        [subjectId, predicate]
    );

    if (existing && existing.object_id !== objectId) {
        // Mark old relation as ended (temporal update)
        runSql(
            "UPDATE relations SET temporal_end = ?, confidence = confidence * 0.5 WHERE id = ?",
            [ts, existing.id]
        );
    }

    // Insert or replace
    runSql("DELETE FROM relations WHERE id = ?", [id]);
    runSql(
        `INSERT INTO relations (id, subject_id, predicate, object_id, properties, temporal_start, temporal_end, confidence, source_summary_id)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
            id,
            subjectId,
            predicate,
            objectId,
            propsJson,
            temporalStart || ts,
            temporalEnd ?? null,
            confidence,
            sourceSummaryId ?? null,
        ]
    );
}

export function getRelationsBySubject(subjectId: string): RelationRow[] {
    return queryAll<RelationRow>(
        "SELECT * FROM relations WHERE subject_id = ? AND temporal_end IS NULL ORDER BY confidence DESC",
        [subjectId]
    );
}

export function getRelationsByObject(objectId: string): RelationRow[] {
    return queryAll<RelationRow>(
        "SELECT * FROM relations WHERE object_id = ? AND temporal_end IS NULL ORDER BY confidence DESC",
        [objectId]
    );
}

export function getRelationsByPredicate(predicate: string): RelationRow[] {
    return queryAll<RelationRow>(
        "SELECT * FROM relations WHERE predicate = ? COLLATE NOCASE AND temporal_end IS NULL ORDER BY confidence DESC",
        [predicate]
    );
}

export function getAllRelations(): RelationRow[] {
    return queryAll<RelationRow>(
        "SELECT * FROM relations WHERE temporal_end IS NULL ORDER BY confidence DESC"
    );
}

export function deleteRelation(id: string): void {
    runSql("DELETE FROM relations WHERE id = ?", [id]);
}

export function getRelationCount(): number {
    const row = queryOne<{ "COUNT(*)": number }>(
        "SELECT COUNT(*) FROM relations WHERE temporal_end IS NULL"
    );
    return row ? row["COUNT(*)"] : 0;
}

// ---------------------------------------------------------------------------
// Summary operations
// ---------------------------------------------------------------------------

export function insertSummary(summary: Omit<SummaryRow, "created_at" | "updated_at">): SummaryRow {
    const ts = now();
    runSql(
        `INSERT INTO summaries (id, tier, content, token_count, created_at, updated_at, session_id, source_ids, metadata)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
            summary.id,
            summary.tier,
            summary.content,
            summary.token_count,
            ts,
            ts,
            summary.session_id ?? null,
            summary.source_ids,
            summary.metadata,
        ]
    );
    return { ...summary, created_at: ts, updated_at: ts };
}

export function updateSummaryContent(
    id: string,
    content: string,
    tokenCount: number,
    metadata?: string
): void {
    const ts = now();
    if (metadata === undefined) {
        runSql(
            "UPDATE summaries SET content = ?, token_count = ?, updated_at = ? WHERE id = ?",
            [content, tokenCount, ts, id]
        );
        return;
    }
    runSql(
        "UPDATE summaries SET content = ?, token_count = ?, metadata = ?, updated_at = ? WHERE id = ?",
        [content, tokenCount, metadata, ts, id]
    );
}

export function getSummariesByTier(tier: number): SummaryRow[] {
    return queryAll<SummaryRow>(
        "SELECT * FROM summaries WHERE tier = ? ORDER BY created_at DESC",
        [tier]
    );
}

export function getSummariesByTierAndSession(
    tier: number, sessionId: string,
    filters?: { after?: string; before?: string; minConfidence?: number; sourceTypes?: string[] }
): SummaryRow[] {
    const params: SqlParam[] = [sessionId, tier];
    let sql = "SELECT * FROM summaries WHERE session_id = ? AND tier = ?";
    // All persisted timestamps use Date.toISOString(). Normalize query offsets too.
    if (filters?.after) {
        sql += " AND created_at >= ?";
        params.push(new Date(filters.after).toISOString());
    }
    if (filters?.before) {
        sql += " AND created_at <= ?";
        params.push(new Date(filters.before).toISOString());
    }
    if (filters?.minConfidence !== undefined) {
        sql += ` AND ${CONFIDENCE} >= ?`;
        params.push(filters.minConfidence);
    }
    if (filters?.sourceTypes) {
        sql += ` AND CASE WHEN json_extract(CASE WHEN json_valid(metadata) THEN metadata ELSE '{}' END, '$.type')
            IN ('summary','event','core','preference','fact')
            THEN json_extract(metadata, '$.type') ELSE 'summary' END IN (SELECT value FROM json_each(?))`;
        params.push(JSON.stringify(filters.sourceTypes));
    }
    return queryAll<SummaryRow>(sql + " ORDER BY created_at DESC, rowid ASC", params);
}

/** Scope vectors by their source row, including legacy rows without session metadata. */
export function getSessionEmbeddings(sessionId: string, dimensions: number) {
    return statement(`SELECT v.source_id, v.embedding FROM summaries s
        JOIN vectors v ON v.source_id = s.id
        WHERE s.session_id = ? AND s.tier IN (0, 1) AND v.dimensions = ?`)
        .iterate(sessionId, dimensions) as Iterable<{ source_id: string; embedding: Uint8Array }>;
}

export function getSummariesByTierExcludingSession(tier: number, sessionId: string): SummaryRow[] {
    return queryAll<SummaryRow>(
        "SELECT * FROM summaries WHERE tier = ? AND (session_id IS NULL OR session_id != ?) ORDER BY created_at DESC",
        [tier, sessionId]
    );
}

export function getSummaryById(id: string): SummaryRow | undefined {
    return queryOne<SummaryRow>("SELECT * FROM summaries WHERE id = ?", [id]);
}

export function getSummariesBySession(sessionId: string): SummaryRow[] {
    return queryAll<SummaryRow>(
        "SELECT * FROM summaries WHERE session_id = ? ORDER BY created_at DESC",
        [sessionId]
    );
}

export function deleteSummary(id: string): void {
    runSql("DELETE FROM summaries WHERE id = ?", [id]);
}

export function getSummaryCountByTier(): Record<number, number> {
    const rows = queryAll<{ tier: number; "COUNT(*)": number }>(
        "SELECT tier, COUNT(*) FROM summaries GROUP BY tier"
    );
    const result: Record<number, number> = { 0: 0, 1: 0, 2: 0, 3: 0 };
    for (const row of rows) {
        result[row.tier] = row["COUNT(*)"];
    }
    return result;
}

export function getTotalSummaryTokens(): number {
    const row = queryOne<{ total: number }>(
        "SELECT COALESCE(SUM(token_count), 0) as total FROM summaries"
    );
    return row ? row.total : 0;
}

// ---------------------------------------------------------------------------
// Vector operations
// ---------------------------------------------------------------------------

export function insertVector(vector: Omit<VectorRow, "created_at">): void {
    const ts = now();
    runSql(
        `INSERT OR REPLACE INTO vectors (id, source_id, source_type, content_preview, embedding, dimensions, metadata, created_at, confidence)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
            vector.id,
            vector.source_id,
            vector.source_type,
            vector.content_preview,
            vector.embedding,
            vector.dimensions,
            vector.metadata,
            ts,
            vector.confidence,
        ]
    );
}

export function getVectorById(id: string): VectorRow | undefined {
    return queryOne<VectorRow>("SELECT * FROM vectors WHERE id = ?", [id]);
}

export function getAllVectors(): VectorRow[] {
    return queryAll<VectorRow>("SELECT * FROM vectors ORDER BY created_at DESC");
}

export function getVectorsBySourceType(sourceType: string): VectorRow[] {
    return queryAll<VectorRow>(
        "SELECT * FROM vectors WHERE source_type = ? ORDER BY created_at DESC",
        [sourceType]
    );
}

export function deleteVector(id: string): void {
    runSql("DELETE FROM vectors WHERE id = ?", [id]);
}

export function deleteVectorsBySourceId(sourceId: string): void {
    runSql("DELETE FROM vectors WHERE source_id = ?", [sourceId]);
}

export function getVectorCount(): number {
    const row = queryOne<{ "COUNT(*)": number }>("SELECT COUNT(*) FROM vectors");
    return row ? row["COUNT(*)"] : 0;
}

// ---------------------------------------------------------------------------
// Access log operations
// ---------------------------------------------------------------------------

export function logAccess(memoryId: string, memoryType: string): void {
    const ts = now();
    runSql(
        "INSERT INTO access_log (memory_id, memory_type, accessed_at) VALUES (?, ?, ?)",
        [memoryId, memoryType, ts]
    );
}

export function getAccessFrequency(memoryId: string): number {
    const row = queryOne<{ "COUNT(*)": number }>(
        "SELECT COUNT(*) FROM access_log WHERE memory_id = ?",
        [memoryId]
    );
    return row ? row["COUNT(*)"] : 0;
}

export function getTopAccessedIds(limit: number = 20): { memory_id: string; count: number }[] {
    return queryAll<{ memory_id: string; count: number }>(
        "SELECT memory_id, COUNT(*) as count FROM access_log GROUP BY memory_id ORDER BY count DESC LIMIT ?",
        [limit]
    );
}

// ---------------------------------------------------------------------------
// Bulk / utility operations
// ---------------------------------------------------------------------------

export function getDatabaseStats(): {
    entities: number;
    relations: number;
    summaries: Record<number, number>;
    vectors: number;
    totalSummaryTokens: number;
} {
    return {
        entities: getEntityCount(),
        relations: getRelationCount(),
        summaries: getSummaryCountByTier(),
        vectors: getVectorCount(),
        totalSummaryTokens: getTotalSummaryTokens(),
    };
}

export function applyConfidenceDecay(decayRate: number): void {
    runSql(
        "UPDATE entities SET confidence = confidence * (1.0 - ?) WHERE confidence > 0.1",
        [decayRate]
    );
    runSql(
        "UPDATE relations SET confidence = confidence * (1.0 - ?) WHERE confidence > 0.1 AND temporal_end IS NULL",
        [decayRate]
    );
    runSql(
        "UPDATE vectors SET confidence = confidence * (1.0 - ?) WHERE confidence > 0.1",
        [decayRate]
    );
}

export function wipeAllData(): void {
    runSql("DELETE FROM access_log");
    runSql("DELETE FROM vectors");
    runSql("DELETE FROM relations");
    runSql("DELETE FROM summaries");
    runSql("DELETE FROM entities");
    runSql("DELETE FROM sessions");
    runSql("DELETE FROM review_chunks");
    runSql("DELETE FROM review_steps");
    runSql("DELETE FROM reviews");
}

// ---------------------------------------------------------------------------
// Session operations
// ---------------------------------------------------------------------------

export function insertSession(session: SessionRow): void {
    runSql(
        `INSERT INTO sessions (id, started_at, ended_at, metadata)
     VALUES (?, ?, ?, ?)`,
        [
            session.id,
            session.started_at,
            session.ended_at ?? null,
            session.metadata,
        ]
    );
}

export function endSessionRecord(sessionId: string): void {
    const ts = now();
    runSql(
        "UPDATE sessions SET ended_at = ? WHERE id = ?",
        [ts, sessionId]
    );
}

/** End one session and create its successor in one SQLite transaction. */
export function transitionSessionRecord(previousSessionId: string, nextSession: SessionRow): void {
    const ts = now();
    withDatabaseTransaction(() => {
        runSql("UPDATE sessions SET ended_at = ? WHERE id = ?", [ts, previousSessionId]);
        runSql(
            `INSERT INTO sessions (id, started_at, ended_at, metadata)
         VALUES (?, ?, ?, ?)`,
            [
                nextSession.id,
                nextSession.started_at,
                nextSession.ended_at ?? null,
                nextSession.metadata,
            ]
        );
    });
}

export function getSessionById(sessionId: string): SessionRow | undefined {
    return queryOne<SessionRow>("SELECT * FROM sessions WHERE id = ?", [sessionId]);
}

export function getRecentSessions(limit: number = 10): SessionRow[] {
    return queryAll<SessionRow>(
        "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
        [limit]
    );
}

export function getActiveSession(): SessionRow | undefined {
    return queryOne<SessionRow>(
        "SELECT * FROM sessions WHERE ended_at IS NULL ORDER BY started_at DESC LIMIT 1"
    );
}

export function insertReview(review: ReviewRow, steps: readonly string[], expiredBefore: string): void {
    withDatabaseTransaction(() => {
        const expired = "review_id IN (SELECT id FROM reviews WHERE updated_at < ?)";
        runSql(`DELETE FROM review_chunks WHERE ${expired}`, [expiredBefore]);
        runSql(`DELETE FROM review_steps WHERE ${expired}`, [expiredBefore]);
        runSql("DELETE FROM reviews WHERE updated_at < ?", [expiredBefore]);
        runSql(
            "INSERT INTO reviews (id, root, profile, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            [review.id, review.root, review.profile, review.created_at, review.updated_at]
        );
        steps.forEach((description, index) => {
            runSql("INSERT INTO review_steps (review_id, step, description) VALUES (?, ?, ?)", [review.id, index + 1, description]);
        });
    });
}

export function getReview(id: string, since: string): ReviewRow | undefined {
    return queryOne<ReviewRow>("SELECT * FROM reviews WHERE id = ? AND updated_at >= ?", [id, since]);
}

export function getReviewSummaries(since: string, limit: number, id?: string): ReviewSummaryRow[] {
    return queryAll<ReviewSummaryRow>(
        `SELECT r.*, COUNT(s.step) AS total, COALESCE(SUM(s.status = 'VALIDATED'), 0) AS validated
     FROM reviews r JOIN review_steps s ON s.review_id = r.id
     WHERE r.updated_at >= ?${id === undefined ? "" : " AND r.id = ?"}
     GROUP BY r.id ORDER BY r.updated_at DESC LIMIT ?`,
        id === undefined ? [since, limit] : [since, id, limit]
    );
}

export function getReviewSteps(reviewId: string): ReviewStepRow[] {
    return queryAll<ReviewStepRow>(
        `SELECT s.step, s.description, s.status,
            (SELECT COUNT(*) FROM review_chunks c WHERE c.review_id = s.review_id AND c.step = s.step) AS chunks,
            (SELECT verdict FROM review_chunks c WHERE c.review_id = s.review_id AND c.step = s.step ORDER BY c.id DESC LIMIT 1) AS last_verdict,
            (SELECT findings FROM review_chunks c WHERE c.review_id = s.review_id AND c.step = s.step ORDER BY c.id DESC LIMIT 1) AS last_findings
     FROM review_steps s WHERE s.review_id = ? ORDER BY s.step`,
        [reviewId]
    );
}

export function recordReviewChunk(chunk: ReviewChunkInput): void {
    const ts = now();
    withDatabaseTransaction(() => {
        runSql(
            "INSERT INTO review_chunks (review_id, step, file, verdict, findings, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            [chunk.reviewId, chunk.step, chunk.file, chunk.verdict, chunk.findings, ts]
        );
        runSql("UPDATE review_steps SET status = ? WHERE review_id = ? AND step = ?", [chunk.stepStatus, chunk.reviewId, chunk.step]);
        runSql("UPDATE reviews SET updated_at = ? WHERE id = ?", [ts, chunk.reviewId]);
    });
}

export function deleteReview(id: string): void {
    withDatabaseTransaction(() => {
        runSql("DELETE FROM review_chunks WHERE review_id = ?", [id]);
        runSql("DELETE FROM review_steps WHERE review_id = ?", [id]);
        runSql("DELETE FROM reviews WHERE id = ?", [id]);
    });
}
