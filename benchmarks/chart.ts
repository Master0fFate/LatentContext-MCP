// Run from the repository root with bun benchmarks/chart.ts.
import { readFileSync, writeFileSync } from "node:fs";

type Point = { name: string; corpus: string; files: number; meanMs: number; textTokens: number; firstMs: number | null };
const rows: Point[] = readFileSync("benchmarks/agent-results.jsonl", "utf8").trim().split("\n").map(line => JSON.parse(line));
const sizes = [64, 256, 1024, 2048, 4096];
const series = [
    ["v4.1-callers", "4.1 callers", "#007859"],
    ["v4.1-source", "4.1 source", "#3964ca"],
    ["v4", "4.0 default", "#b34025"],
    ["rg", "ripgrep", "#75509a"],
    ["rg-context", "ripgrep ±10", "#79520c"],
];
function average(name: string, files: number, metric: "meanMs" | "textTokens" | "firstMs") {
    const values = rows.filter(r => r.name === name && r.files === files).map(r => r[metric]!);
    return values.reduce((a,b) => a+b) / values.length;
}
const out: string[] = [`<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="1050" viewBox="0 0 1280 1050" role="img" aria-labelledby="title desc">
<title id="title">LatentContext code navigation benchmarks</title>
<desc id="desc">Mean warm query time, visible text tokens and first response time for TypeScript codebases of 64 to 4096 files. Both axes are linear. Lower is better.</desc>
<rect width="1280" height="1050" fill="#fafaf6"/>
<g font-family="Inter, Segoe UI, DejaVu Sans, sans-serif" fill="#15272b">`];
function label(x: number, y: number, txt: string, size=16, color="#15272b", weight=400, anchor="start") {
    out.push(`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${txt}</text>`);
}
function line(x1:number,y1:number,x2:number,y2:number,stroke="#d9dfdb") {
    out.push(`<path d="M${x1} ${y1}L${x2} ${y2}" stroke="${stroke}" />`);
}
label(56,44,"LATENTCONTEXT   /   4.1.0                                    MCP  BENCHMARKS",15,"#007859",700);
label(56,95,"Find a definition and its direct caller",40,"#15272b",700);
label(56,130,"Generated TypeScript projects   ·   75 warm lookups per series and size   ·   Linux x64   ·   Lower is better",18,"#415558");
const left = 110, right = 932;
const x = (n: number) => left + (right-left)*n/4096;
function panel(top: number, h: number, title: string, metric: "meanMs" | "textTokens" | "firstMs", step: number) {
    const selected = series.filter(([key]) => metric !== "firstMs" || key==="v4" || key==="v4.1-callers");
    const high = Math.max(...selected.flatMap(([key])=>sizes.map(n=>average(key,n,metric))));
    const tick = Math.ceil(high / (step*4))*step;
    const bottom = top+h;
    const y = (v:number) => bottom - v*h/(4*tick);
    label(56,top-23,title,21,"#15272b",700);
    label(1208,top-23,"AT 4,096 FILES",13,"#526367",700,"end");
    for(let i=0;i<=4;i++) {
        const yy = y(i*tick);
        line(left,yy,right,yy);
        label(left-14,yy+5,String(i*tick),14,"#526367",400,"end");
    }
    for (const n of sizes) {
        line(x(n),top,x(n),bottom,"#e8eae5");
        label(x(n),bottom+23,n.toLocaleString("en-US"),14,"#526367",400,"middle");
    }
    const lines = selected.map(([key,name,color])=>({name,color,points:sizes.map(n=>average(key,n,metric))}))
        .sort((a,b)=>b.points.at(-1)!-a.points.at(-1)!);
    let lastY = top-28;
    for(const [i,{name,color,points}] of lines.entries()) {
        const d = points.map((v,i)=>`${x(sizes[i])},${y(v)}`).join(" ");
        out.push(`<polyline points="${d}" stroke="${color}" fill="none" stroke-width="2.7" stroke-linejoin="round"/>`);
        points.forEach((v,i)=>out.push(`<circle cx="${x(sizes[i])}" cy="${y(v)}" r="5.6" stroke="#fafaf6" stroke-width="1.5" fill="${color}"/>`));
        const v=points.at(-1)!;
        const yy=Math.min(bottom-27*(lines.length-i-1), Math.max(lastY+27,y(v)));
        lastY=yy;
        line(right+8,y(v),right+43,yy,color);
        label(right+53,yy+5,name,16,color,600);
        label(1208,yy+5,v.toFixed(metric==="meanMs"?2:0),16,color,700,"end");
    }
}
panel(206,180,"Warm response time  /  ms","meanMs",2);
panel(478,180,"Response text  /  cl100k tokens","textTokens",50);
panel(750,145,"First MCP response including indexing  /  ms","firstMs",100);
label(520,948,"Files in project",16,"#415558",600,"middle");
line(56,969,1212,969);
label(56,998,"Timed through the MCP client or a new ripgrep process. First response includes launch and handshake.",16,"#415558");
label(56,1025,"Text counts exclude structured metadata. For complete results and the real-repository check, see benchmarks/README.md.",15,"#415558");
out.push("</g></svg>");
writeFileSync("benchmarks/navigation.svg", out.join("\n"));
