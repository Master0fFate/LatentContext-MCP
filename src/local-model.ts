import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-web/wasm";
import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm" with { type: "file" };
import { existsSync } from "node:fs";
import { mkdir, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import { getConfig } from "./config.js";

// The executable contains the tokenizer and inference engine. Only model data
// is external. A local directory works offline, including on first launch.
async function modelFile(model: string, name: string): Promise<string> {
    if (existsSync(model)) return join(model, name);
    if (!/^[\w-]+\/[\w.-]+$/.test(model) || model.endsWith("/..") || model.endsWith("/.")) {
        throw new Error("Expected an existing model directory or owner/model");
    }
    const dir = join(getConfig().storage.dataDir, "models", model);
    const path = join(dir, name);
    if (existsSync(path)) return path;
    const response = await fetch(`https://huggingface.co/${model}/resolve/main/${name}`, {
        signal: AbortSignal.timeout(60000),
    });
    if (!response.ok) throw new Error(`Model download failed (${response.status}) for ${name}`);
    await mkdir(join(dir, "onnx"), { recursive: true });
    const temp = path + "." + process.pid + ".tmp";
    try {
        await Bun.write(temp, response);
        await rename(temp, path);
    } finally {
        await rm(temp, { force: true });
    }
    return path;
}

export async function loadModel(model: string) {
    const [json, config, weights] = await Promise.all(
        ["tokenizer.json", "tokenizer_config.json", "onnx/model.onnx"].map(name => modelFile(model, name))
    );
    const options = await Bun.file(config).json();
    const tokenizer = new Tokenizer(await Bun.file(json).json(), options);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmBinary = await Bun.file(wasm).arrayBuffer();
    const session = await ort.InferenceSession.create(new Uint8Array(await Bun.file(weights).arrayBuffer()));
    const maxLength = Math.min(512, options.model_max_length || 512);
    async function encode(text: string): Promise<number[]> {
        const { ids } = tokenizer.encode(text);
        if (ids.length > maxLength) ids.splice(maxLength - 1, ids.length - maxLength);
        const tensor = (values: number[]) =>
            new ort.Tensor("int64", BigInt64Array.from(values, BigInt), [1, ids.length]);
        const inputs: Record<string, ort.Tensor> = { input_ids: tensor(ids), attention_mask: tensor(ids.map(() => 1)) };
        if (session.inputNames.includes("token_type_ids")) inputs.token_type_ids = tensor(ids.map(() => 0));
        const outputs = await session.run(inputs);
        const hidden = outputs.last_hidden_state ?? outputs[session.outputNames[0]];
        const width = hidden.dims.at(-1)!;
        const pooled = new Array<number>(width).fill(0);
        const data = hidden.data as Float32Array;
        // No padding for single inputs. Normalization cancels the mean divisor.
        for (let i = 0; i < data.length; i++) pooled[i % width] += data[i];
        const norm = Math.hypot(...pooled) || 1;
        return pooled.map(x => x / norm);
    }
    return async (input: string | string[]) => {
        const vectors: number[][] = [];
        for (const text of typeof input === "string" ? [input] : input) vectors.push(await encode(text));
        return { tolist: () => vectors };
    };
}
