import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { createHash } from "node:crypto";

const dest = process.argv[2];
if (!dest) throw new Error("Provide an output directory");
const url = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/";
await mkdir(join(dest, "onnx"), {recursive:true});
for (const [file, hash] of Object.entries({
    "config.json": "7135149f7cffa1a573466c6e4d8423ed73b62fd2332c575bf738a0d033f70df7",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    "onnx/model.onnx": "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
})) {
    const target = join(dest, file);
    const proc = Bun.spawn(["curl","-fsSL","--retry","3","-o",target,url+file], {stderr:"inherit"});
    if (await proc.exited || createHash("sha256").update(await Bun.file(target).bytes()).digest("hex") !== hash) {
        throw Error("Failed to verify " + file);
    }
}
