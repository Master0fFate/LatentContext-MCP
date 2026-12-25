import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { countTokens } from "../../src/token-counter.js";

for (const [profile, exe] of [["previous",process.env.LC_PREVIOUS],["full",process.env.LC_BINARY],["code",process.env.LC_BINARY]]) {
    if (!exe && profile==="previous") continue;
    const client = new Client({name:"discovery", version:"1"});
    const dir = mkdtempSync(join(tmpdir(),"lc-discovery-"));
    try {
        await client.connect(new StdioClientTransport({command:resolve(exe ?? "dist/latentcontext"), cwd:dir, env:{
            LATENTCONTEXT_CODE_ROOT:dir,LATENTCONTEXT_DATA_DIR:dir,LATENTCONTEXT_CODE_ONLY:profile==="code"?"1":"0"
        }}));
        const {tools} = await client.listTools();
        const functions = tools.map(({name,description,inputSchema})=>({name,description,parameters:inputSchema}));
        console.log(JSON.stringify({version:client.getServerVersion()?.version,profile,tools:tools.length,
            inputDefinitionTokens: countTokens(JSON.stringify(functions)), rawListTokens: countTokens(JSON.stringify({tools})),
            instructionTokens: countTokens(client.getInstructions() ?? "")}));
    } finally {
        await client.close();
        rmSync(dir,{recursive:true,force:true,maxRetries:10,retryDelay:200});
    }
}
