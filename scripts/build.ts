import { buildParser } from "./parsers.js";
import { runtimeKey } from "../src/native.js";
import { basename, join, resolve } from "node:path";
import { readFileSync, readdirSync } from "node:fs";

// The ORT loader constructs a dynamic path. Bundle the matching platform
// files explicitly so the executable also works outside the checkout.
const bin = resolve("node_modules/onnxruntime-node/bin/napi-v6", process.platform, process.arch);
const files = readdirSync(bin).filter(name => !/\.1\.\d+\.\d+\.dylib$/.test(name));
if (!files.includes("onnxruntime_binding.node")) throw Error("Missing CPU runtime for " + bin);
const imports = files.map((name, i) =>
    `import file${i} from ${JSON.stringify(join(bin, name))} with {type:"file"};`).join("\n");
const assets = files.map((name, i) => `[${JSON.stringify(name)}, file${i}]`).join(",");
const native = Bun.argv.includes("--wasm-only") ? null : await buildParser();
const key = native && runtimeKey([{name: basename(native), data: readFileSync(native)}]);
await Bun.build({
    target: "bun",
    // Keep import.meta.url relative to the embedded worker and config modules.
    format: "esm",
    bytecode: true,
    entrypoints: ["src/index.ts", "src/code-worker.ts"],
    compile: { outfile: "dist/latentcontext", autoloadDotenv: false, autoloadBunfig: false },
    plugins: [{
        name: "embed-runtimes",
        setup(build) {
            if (native) build.onLoad({filter: /[/\\]parser-asset\.ts$/}, () => ({
                contents: `import parserAsset from ${JSON.stringify(native)} with { type: "file" }; export { parserAsset }; export const parserKey = ${JSON.stringify(key)};`,
                loader: "js",
            }));
            build.onLoad({filter: /onnxruntime-node[/\\]dist[/\\]binding\.js$/}, ({path}) => {
                const js = readFileSync(path, "utf8");
                const code = js.replace(/require\(`[^\n]+onnxruntime_binding\.node`\)/, `loadBinding([${assets}])`);
                if (js === code) throw Error("Unexpected ONNX Runtime loader");
                return {
                    loader: "js",
                    contents: imports + `\nimport {loadBinding} from ${JSON.stringify(resolve("src/native.ts"))};\n` + code,
                };
            });
        }
    }],
});
