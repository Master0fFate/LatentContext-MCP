import lens0 from "../prompts/cybersec-auditor-general-v2.0.md" with { type: "text" };
import lens1 from "../prompts/design-audit-director-v2.0.md" with { type: "text" };
import lens2 from "../prompts/performance-reliability-auditor-v2.0.md" with { type: "text" };
import lens3 from "../prompts/universal-auditor-general-v3.md" with { type: "text" };
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { log } from "./logger.js";

export const REVIEW_PROFILES_ENV = "LATENTCONTEXT_REVIEW_PROFILES";

const bundled = [
    ["cybersec-auditor-general-v2.0", lens0],
    ["design-audit-director-v2.0", lens1],
    ["performance-reliability-auditor-v2.0", lens2],
    ["universal-auditor-general-v3", lens3],
] as const;

export interface ReviewProfile {
    id: string;
    title: string;
    body: string;
}

export function loadReviewProfiles(dir = process.env[REVIEW_PROFILES_ENV]?.trim()): ReviewProfile[] {
    if (!dir) return bundled.map(([id, body]) => ({
        id, title: /^#\s+(.+)$/m.exec(body)?.[1].trim() ?? id, body,
    }));
    let names: string[];
    try {
        names = readdirSync(dir).filter((name) => name.toLowerCase().endsWith(".md")).sort();
    } catch (error) {
        log("warning", `Review profiles unavailable in ${dir}`, error);
        return [];
    }
    const profiles = new Map<string, ReviewProfile>();
    for (const name of names) {
        const id = name.slice(0, -3).toLowerCase();
        if (profiles.has(id)) continue;
        const body = readFileSync(join(dir, name), "utf8");
        profiles.set(id, { id, title: /^#\s+(.+)$/m.exec(body)?.[1].trim() ?? id, body });
    }
    return [...profiles.values()];
}

export function defaultReviewProfile(profiles: readonly ReviewProfile[]): ReviewProfile | undefined {
    const universal = profiles
        .filter((profile) => profile.id.startsWith("universal-auditor"))
        .sort((a, b) => b.id.localeCompare(a.id, undefined, { numeric: true }));
    return universal[0] ?? profiles[0];
}
