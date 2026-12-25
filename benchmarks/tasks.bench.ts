import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { tmpdir } from "node:os";
import assert from "node:assert/strict";

const repos = {
    express: ["cd7d4397c398a3f3ecadeaf9ef6ac1377bd414c4", "lib"],
    flask: ["2c1b30d0503cfb064f1cb252e6614a06915a362a", "src/flask"],
    requests: ["b25c87d7cb8d6a18a37fa12442b5f883f9e41741", "src/requests"],
};
const tasks = [
    ["express", "compileTrust", "utils.js:192 application.js:371"],
    ["flask", "_endpoint_from_view_func", "sansio/scaffold.py:701 sansio/app.py:614 sansio/blueprints.py:105"],
    ["requests", "select_proxy", "utils.py:828 adapters.py:443 adapters.py:493 adapters.py:537"],
    ["express", "setCharset", "utils.js:223 response.js:161"],
    ["flask", "find_package", "sansio/scaffold.py:754 sansio/app.py:518"],
    ["requests", "get_encoding_from_headers", "utils.py:529 utils.py:605 adapters.py:355"],
] as const;
const binary = resolve(process.env.LC_BINARY ?? "dist/latentcontext");
const base = resolve(process.env.LC_REPOS ?? "../lab");
const endpoint = "http://127.0.0.1:39876/v1/chat/completions";
const modes = ["rg", "latent"] as const;
type Mode = typeof modes[number];
function lines(root: string, file: string, start: number, end: number) {
    const path = realpathSync(resolve(root, file));
    if (!path.startsWith(root + sep) || start < 1 || end < start || end - start >= 40) throw Error();
    return readFileSync(path, "utf8").split("\n").slice(start-1, end).map((v,i)=> (start+i)+" "+v).join("\n");
}

async function run(task: typeof tasks[number], mode: Mode, trial: number) {
    const [repo, symbol, expected] = task;
    const [sha, subdir] = repos[repo];
    const root = realpathSync(join(base, repo, subdir));
    assert.equal(execFileSync("git", ["rev-parse","HEAD"], {cwd:root,encoding:"utf8"}).trim(), sha);
    const dir = mkdtempSync(join(tmpdir(), "lc-task-"));
    const client = new Client({name:"local-agent",version:"1"});
    const tool = mode === "rg" ? "whole-word ripgrep" : "LatentContext definitions and callers";
    const messages = [
        {role:"system",content:`You are a code navigation agent. Each turn output one command only. SEARCH identifier (${tool}), READ file firstLine lastLine, or FINAL file:line file:line ... . Search before answering. Example: SEARCH get_value`},
        {role:"user",content:`Locate the definition and all direct call sites of ${symbol}. Give paths and start lines only. Ignore imports, comments and references.`},
    ];
    const turns = [];
    let answer = "", input = 0, output = 0, cached = 0, searches = 0;
    const start = performance.now();
    try {
        if (mode === "latent") await client.connect(new StdioClientTransport({command:binary, cwd:root,
            env:{LATENTCONTEXT_CODE_ROOT:root,LATENTCONTEXT_DATA_DIR:dir}}));
        for (let i=0; i<5; i++) {
            const response = await fetch(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},
                body: JSON.stringify({model:"qwen",messages,temperature:0,seed:41,max_tokens:128,cache_prompt:i>0})});
            assert.ok(response.ok, String(response.status));
            const {choices,usage} = await response.json() as {choices:{message:{content:string}}[],usage:{
                prompt_tokens:number,completion_tokens:number,prompt_tokens_details?:{cached_tokens:number}}};
            const action = choices[0].message.content.trim();
            turns.push({action, usage});
            input += usage.prompt_tokens;
            output += usage.completion_tokens;
            cached += usage.prompt_tokens_details?.cached_tokens ?? 0;
            messages.push({role:"assistant",content:action});
            if (action.startsWith("FINAL ") || /^[.\w/-]+:\d/.test(action)) {
                answer=action.replace(/^FINAL\s+/, ""); break;
            }
            const search = /^SEARCH\s+([a-zA-Z_$][\w$]*)$/.exec(action);
            const read = /^READ\s+(\S+)\s+(\d+)\s+(\d+)$/.exec(action);
            let result = "Invalid command. Use SEARCH identifier, READ path start end, or FINAL path:line ...";
            if (search) {
                searches++;
                if (mode === "latent") {
                    const r = await client.callTool({name:"code_explore", arguments:{query:search[1],mode:"callers"}});
                    assert.ok(!r.isError);
                    result = (r.content as {text:string}[])[0].text;
                } else {
                    try {
                        result = execFileSync("rg", ["--no-config","--no-heading","-n","-w","-F","--",search[1],"."],
                            {cwd:root,encoding:"utf8"}).replace(/^\.\//gm,"").trimEnd();
                    } catch (e) {
                        if ((e as {status:number}).status!==1) throw e;
                        result = "No matches";
                    }
                }
            } else if (read) {
                try { result=lines(root, read[1], +read[2], +read[3]); } catch { result="Invalid file or range (max 40 lines)"; }
            }
            messages.push({role:"user",content:result.slice(0,4000)+"\nReturn FINAL followed by definition and direct call start locations only. Exclude imports and comments. Use path:line, no ranges. Or request more evidence."});
        }
        const ms = Math.round(performance.now()-start);
        const locations = answer.split(/[\s,]+/).map(x=>x.replace(/^\.\//,"")).sort().join(" ");
        const pass = searches>0 && locations===expected.split(" ").sort().join(" ");
        console.log(JSON.stringify({trial,repo,symbol,mode,ms,input,output,cached,total:input+output,pass,turns}));
    } finally {
        await client.close();
        rmSync(dir,{recursive:true,force:true});
    }
}
for(let trial=1;trial<=2;trial++) {
    for(const [index, task] of tasks.entries()) {
        for(const mode of (index+trial)%2 ? modes : [...modes].reverse()) await run(task,mode,trial);
    }
}
