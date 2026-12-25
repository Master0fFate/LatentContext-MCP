import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

// A platform loader needs the shared libraries next to the Node-API addon.
// Keep them out of the indexed project. Check every byte before loading,
// including when reusing the files on Windows where open DLLs are locked.
export function loadBinding(files: [string, string][]) {
    const bytes = files.map(([name, path]) => ({ name, data: readFileSync(path) }));
    const hash = createHash("sha256");
    for (const { name, data } of bytes) hash.update(name).update(data);
    const dir = join(homedir(), ".cache", "latentcontext", hash.digest("hex"));
    mkdirSync(dir, {recursive: true, mode: 0o700});
    for (const { name, data } of bytes) {
        const path = join(dir, name);
        try {
            writeFileSync(path, data, {flag: "wx", mode: 0o700});
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
            if (!readFileSync(path).equals(data)) throw Error("Invalid cached runtime file " + path);
        }
    }
    return require(join(dir, "onnxruntime_binding.node"));
}
