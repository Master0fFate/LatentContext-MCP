import { test } from "bun:test";
import { removeServerDirectory } from "./cleanup.js";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { countTokens } from "../src/token-counter.js";
import { searchText } from "../src/code-text.js";

test("text exploration skips unreadable files, private files, ignored subtrees, links and escapes", () => {
    const dir = mkdtempSync(join(tmpdir(),"lc-text-"));
    const root = join(dir, "root");
    try {
        mkdirSync(join(root, "docs"), {recursive:true});
        writeFileSync(join(dir,"escape"), "needle outside");
        if (process.platform !== "win32") {
            symlinkSync(join(dir,"escape"),join(root,"link"));
            symlinkSync(dir,join(root,"parent"));
        }
        for (const [file, content] of Object.entries({
            "docs/.gitignore":"hidden.xyz", "docs/hidden.xyz":"needle hidden", "docs/open.xyz":"needle visible",
            ".env":"needle private", "private.key":"needle key", "huge": "needle"+"a".repeat(1_500_001),
            "binary.odd": "needle\0rest", "invalid":Buffer.from([255,254,253]),
        })) writeFileSync(join(root,file),content);
        const opts={maxLines:10,maxFiles:20,budget:512,start:1,prefix:""};
        assert.deepEqual(searchText(root,{...opts,mode:"text",query:"needle"}).lines,["docs/open.xyz:1 needle visible"]);
        for (const query of ["huge","binary.odd","invalid","docs/hidden.xyz","../escape","docs/../../escape",
            ".env","private.key","link","parent/escape",join(dir,"escape")]) {
            assert.deepEqual(searchText(root,{...opts,mode:"read",query}).lines,[],query);
        }
    } finally { rmSync(dir,{recursive:true,force:true}); }
});

test("code-only MCP handles custom grammars, arbitrary text, mixed edit batches and live updates", async () => {
    const dir = mkdtempSync(join(tmpdir(), "lc-slim-"));
    const data = join(dir,".latentcontext");
    const client = new Client({name:"scope-test",version:"1"});
    try {
        mkdirSync(join(dir,"src"));
        mkdirSync(join(dir,"src-old"));
        writeFileSync(join(dir,"src","no_suffix"), "def simple():\n    return 32\n");
        writeFileSync(join(dir,"src","Jobfile"), "def collect():\n    return 17\n");
        writeFileSync(join(dir,"src","dispatch.custom"), "function dispatch() {\n  return collect();\n}");
        writeFileSync(join(dir,"src-old","also.custom"), "function dispatch() {return 19;}");
        writeFileSync(join(dir,"src","pipeline.wxyz"), "plan α\ndeliver-to-moon\nend");
        writeFileSync(join(dir,"NOTES"), "β ".repeat(1000));
        await client.connect(new StdioClientTransport({
            command:process.env.LC_BINARY || process.execPath,
            args:process.env.LC_BINARY ? [] : [resolve("src/index.ts")],cwd:dir,
            env:{LATENTCONTEXT_DATA_DIR:data,LATENTCONTEXT_CODE_ROOT:dir,LATENTCONTEXT_CODE_ONLY:"1",
                LATENTCONTEXT_EXTENSIONS:JSON.stringify({".custom":"javascript",Jobfile:"python"}),
                LATENTCONTEXT_HIDE_CONSOLE:"0"},
        }));
        assert.deepEqual((await client.listTools()).tools.map(t=>t.name),["code_explore"]);
        const ask = async (args:Record<string,unknown>)=>{
            const r=await client.callTool({name:"code_explore",arguments:args});
            assert.ok(!r.isError,JSON.stringify(r));
            assert.equal(r.structuredContent,undefined);
            return (r.content as {text:string}[])[0].text;
        };
        const edits=await ask({query:"dispatch missing collect simple",mode:"edit",scope:"src",contains:"return"});
        assert.match(edits,/dispatch src\/dispatch.custom\n2   return collect/);
        assert.match(edits,/missing \(not found\)/);
        assert.match(edits,/collect src\/Jobfile\n2     return 17/);
        assert.match(edits,/simple src\/no_suffix\n2     return 32/);
        assert.doesNotMatch(edits,/src-old|function dispatch/);
        assert.match(await ask({query:"collect",mode:"callers"}),/dispatch.custom:2/);
        assert.match(await ask({query:".wxyz",mode:"files"}),/^src\/pipeline.wxyz$/);
        assert.match(await ask({query:"deliver-to-moon"}),/Literal text matches[\s\S]*pipeline.wxyz:2/);
        assert.match(await ask({query:"src/pipeline.wxyz",mode:"read",start_line:2,max_lines:1}),/\n2 deliver-to-moon\n…/);
        assert.ok(countTokens(await ask({query:"NOTES",mode:"read",token_budget:64}))<=64);
        writeFileSync(join(dir,"src","pipeline.wxyz"), "changed-now");
        assert.match(await ask({query:"changed-now",mode:"text",scope:"src"}),/pipeline.wxyz:1/);
        assert.ok(!existsSync(join(data,"memory.db")));
    } finally {
        await client.close();
        await removeServerDirectory(dir);
    }
});
