import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

export function runtimeKey(files: {name: string; data: Uint8Array}[]): string {
    const hash = createHash("sha256");
    for (const {name, data} of files) hash.update(name).update(data);
    return hash.digest("hex");
}

// A platform loader needs the shared libraries next to the Node-API addon.
// Publish a complete, private directory atomically so concurrent MCP hosts
// never try to load a partly written DLL. Never load from the indexed repo.
export function installRuntime(files: [string, string][], key?: string) {
    const bytes = files.map(([name, path]) => ({ name, data: readFileSync(path) }));
    const cache = join(homedir(), ".cache", "latentcontext");
    // The standalone build can precompute the directory key. Always check
    // the installed file against the embedded bytes, even on a cache hit.
    const dir = join(cache, key ?? runtimeKey(bytes));
    if (!existsSync(dir)) {
        mkdirSync(cache, {recursive: true, mode: 0o700});
        const staging = mkdtempSync(join(cache, "runtime-"));
        try {
            for (const { name, data } of bytes) writeFileSync(join(staging, name), data, {mode: 0o700});
            renameSync(staging, dir);
        } catch (error) {
            rmSync(staging, {recursive: true, force: true});
            if (!existsSync(dir)) throw error;
        }
    }
    for (const { name, data } of bytes) {
        const path = join(dir, name);
        if (!readFileSync(path).equals(data)) throw Error("Invalid cached runtime file " + path);
    }
    return dir;
}

export function loadBinding(files: [string, string][]) {
    return require(join(installRuntime(files), "onnxruntime_binding.node"));
}
