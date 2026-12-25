import { lstatSync, readFileSync, realpathSync } from "node:fs";
import { isAbsolute, join, relative } from "node:path";
import { isPathIgnored, MAX_FILE_BYTES, scanTree } from "./code-scan.js";

export interface TextRequest {
    mode: "files" | "text" | "read";
    query: string;
    scope?: string;
    maxFiles: number;
    start: number;
    maxLines: number;
    budget: number;
    prefix: string;
}

export interface TextHits {
    lines: string[];
    files: number;
    limited: boolean;
}

const utf8 = new TextDecoder("utf-8", { fatal: true });
const PRIVATE = /(^|\/)(?:\.env(?:\..*)?|\.netrc|\.npmrc|\.pypirc|\.ssh|\.aws|id_(?:rsa|dsa|ecdsa|ed25519)|[^/]+\.(?:pem|p12|pfx|key))($|\/)/i;

function valid(path: string) {
    return !isAbsolute(path) && !path.includes(":") && !path.includes("\0")
        && path.split("/").every(x => x && x !== "." && x !== "..") && !PRIVATE.test(path);
}

// Called on a worker. Walk the existing ignore rules independently of the
// grammar index so unknown suffixes don't turn cold startup into a full read.
export function searchText(root: string, request: TextRequest): TextHits {
    const {mode, query, maxFiles, start, maxLines, prefix} = request;
    const base = realpathSync(root);
    const scope = request.scope?.replaceAll("\\", "/").replace(/^\.\//, "").replace(/\/+$/, "");
    const needle = query.replaceAll("\\", "/").replace(/^\.\//, "");
    if (scope && !valid(scope)) throw Error("Scope must be project-relative.");
    const hits: TextHits = {lines: [], files: 0, limited: false};
    const limit = 200_000;
    const paths = mode === "read" ? [needle] : scanTree(base, "", limit, true).files.map(f=>f.path).sort();
    if (paths.length === limit) hits.limited = true;
    let bytes = 0;
    for (const path of paths) {
        if (!valid(path) || (scope && path !== scope && !path.startsWith(scope + "/"))) continue;
        if (mode === "files" && query !== "*" && !path.toLowerCase().includes(needle.toLowerCase())) continue;
        if (hits.files >= maxFiles || hits.lines.length >= maxLines) {
            hits.limited = true;
            break;
        }
        let text: string;
        try {
            const absolute = join(base, path);
            // Do not follow links even if an intermediate directory is a link.
            const actual = relative(base, realpathSync(absolute)).replaceAll("\\", "/");
            if (actual !== path || (mode === "read" && isPathIgnored(base, path))) continue;
            const stat = lstatSync(absolute);
            if (!stat.isFile() || stat.size > MAX_FILE_BYTES) continue;
            const buffer = readFileSync(absolute);
            if (buffer.includes(0)) continue;
            text = utf8.decode(buffer);
        } catch { continue; }
        const label = prefix + path;
        if (mode === "files") {
            hits.lines.push(label);
            hits.files++;
            continue;
        }
        if (mode === "text" && !text.includes(query)) continue;
        const rows = text.split(/\r?\n/);
        let matched = false;
        for (let i=start-1; i<rows.length; i++) {
            const line = rows[i];
            const at = mode === "read" ? 0 : line.indexOf(query);
            if (at < 0) continue;
            if (hits.lines.length >= maxLines || bytes >= request.budget * 12) {
                hits.limited = true;
                break;
            }
            if (!matched) {
                hits.files++;
                matched = true;
            }
            const left = Math.max(0, at-100);
            const excerpt = (left ? "…" : "") + line.slice(left,left+500) + (line.length>left+500 ? "…" : "");
            const row = mode === "read" ? i+1+" "+excerpt : label+":"+(i+1)+" "+excerpt;
            hits.lines.push(row);
            bytes += Buffer.byteLength(row);
        }
        if (mode === "read" && matched) hits.lines.unshift(label);
        if (bytes >= request.budget * 12) { hits.limited = true; break; }
    }
    return hits;
}
