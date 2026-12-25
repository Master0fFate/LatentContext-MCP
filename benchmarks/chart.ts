// Run from the project root. All coordinates and labels derive from the two result files.
import { readFileSync, writeFileSync } from "node:fs";

const read = <T>(name: string): T[] => readFileSync("benchmarks/"+name+".jsonl","utf8").trim().split("\n").map(v=>JSON.parse(v));
const bg="#0c121c", ink="#f2f6ff", dim="#acbed6", grid="#2a3a50", mint="#50e5be", amber="#ffbb74";
const mean = (a:number[]) => a.reduce((x,y)=>x+y,0)/a.length;
const fmt=(n:number)=>Math.round(n).toLocaleString("en-US");
let svg:string[]=[];
type Style={key:string, label:string, color:string, shape:"dot"|"diamond"|"square"|"triangle", dash?:string};
const lc:Style={key:"4.1.1-callers",label:"4.1.1 callers",color:mint,shape:"dot"};
const rg:Style={key:"rg",label:"ripgrep",color:amber,shape:"diamond",dash:"9 6"};
const v41:Style={key:"4.1.0-callers",label:"4.1.0 callers",color:"#c2a1ff",shape:"square",dash:"3 6"};
const v40:Style={key:"4.0.0-default",label:"4.0 default",color:"#78baff",shape:"triangle"};
const ctx:Style={key:"rg-context",label:"ripgrep ±10",color:"#ff92ae",shape:"square",dash:"3 6"};

function text(x:number,y:number,value:string,size=18,color=dim,weight=400,anchor="start") {
    svg.push(`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${value}</text>`);
}
function line(x:number,y:number,u:number,v:number,color=grid,w=1,dash="none") {
    svg.push(`<path d="M${x} ${y}L${u} ${v}" stroke="${color}" stroke-width="${w}" stroke-dasharray="${dash}"/>`);
}
function mark(x:number,y:number,s:Style) {
    const shape = {dot:'<circle r="6.8"/>',diamond:'<path d="M0 -9L9 0 0 9 -9 0Z"/>',
        square:'<rect x="-7" y="-7" width="14" height="14" rx="2"/>',triangle:'<path d="M0 -9L9 7 -9 7Z"/>'}[s.shape];
    svg.push(`<g transform="translate(${x} ${y})" fill="${s.color}" stroke="${bg}" stroke-width="2">${shape}</g>`);
}
function key(x:number,y:number,s:Style,label=s.label) {
    line(x,y,x+44,y,s.color,3,s.dash);
    mark(x+22,y,s);
    text(x+56,y+6,label,18,ink,600);
}
function start(height:number,title:string,subtitle:string,section:string) {
    svg=[`<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="${height}" viewBox="0 0 1200 ${height}" role="img" aria-labelledby="name detail">
<title id="name">${title}</title><desc id="detail">${subtitle}</desc>
<defs><linearGradient id="wash" x1="0" x2="1" y1="0" y2="0.35"><stop stop-color="#122831"/><stop offset="1" stop-color="${bg}"/></linearGradient></defs>
<rect width="1200" height="${height}" rx="22" fill="url(#wash)"/>
<g font-family="Inter,Segoe UI,DejaVu Sans,sans-serif" style="font-variant-numeric:tabular-nums" stroke-linecap="round">`];
    text(46,45,"LATENTCONTEXT   /   4.1.1",16,mint,700);
    text(1154,45,section,16,dim,600,"end");
    text(46,101,title,38,ink,700);
    text(46,140,subtitle,19);
}
function end(file:string) {
    writeFileSync("benchmarks/"+file+".svg",svg.join("\n")+"\n</g></svg>\n");
}

type Task={repo:string, mode:string, symbol:string, total:number, ms:number, pass:boolean};
function agents() {
    const rows=read<Task>("task-results");
    const groups=[...new Set(rows.map(t=>t.symbol))].sort((a,b)=>rows.find(t=>t.symbol===a)!.repo.localeCompare(rows.find(t=>t.symbol===b)!.repo));
    if (groups.length!==6 || rows.length!==24) throw Error("Incomplete tasks");
    start(804,"Agent time and token use by task","Qwen3 4B Instruct   ·   Six navigation tasks   ·   Two attempts per tool and task   ·   Lower is better","01    /    AGENT TASKS");
    key(46,188,lc,"LatentContext"); key(310,188,rg);
    text(1154,194,"Means include unsuccessful attempts",17,dim,400,"end");
    line(46,222,1154,222);
    text(46,263,"Project and symbol",19,ink,700);
    const metrics=["total","ms"] as const;
    for(const [j,metric] of metrics.entries()) {
        const a=372+j*409,b=a+352, unit=j?1000:1;
        const val=(symbol:string,method:string)=>mean(rows.filter(r=>r.symbol===symbol && r.mode===method).map(r=>r[metric]))/unit;
        const max=Math.max(...groups.flatMap(g=>[val(g,"rg"),val(g,"latent")]));
        const step=Math.ceil(max/(j?20:200))*(j?5:50);
        const x=(n:number)=>a+(b-a)*n/(4*step);
        text(a,263,j?"Wall time (seconds)":"Input + output tokens",19,ink,700);
        for(let i=0;i<=4;i++) {
            const xx=x(i*step);
            text(xx,298,String(i*step),16,dim,400,"middle"); line(xx,312,xx,644);
        }
        groups.forEach((g,i)=>{
            const y=339+i*56, u=val(g,"latent"),v=val(g,"rg");
            if(!j) {
                const repo=rows.find(r=>r.symbol===g)!.repo;
                text(46,y-6,repo[0].toUpperCase()+repo.slice(1),15,dim,600);
                text(46,y+15,g,17,ink,500);
                if(i%2===1 && i<5) line(46,y+29,1154,y+29);
            }
            line(x(u),y+5,x(v),y-5,"#65839e",3);
            for(const [n,s,left,dy] of [[u,lc,u<=v,5],[v,rg,v<u,-5]] as const) {
                mark(x(n),y+dy,s);
                text(x(n)+(left?-14:14),y+dy+6,n.toFixed(j?1:0),17,s.color,700,left?"end":"start");
            }
        });
    }
    line(46,666,1154,666);
    for(const [i,mode] of ["latent","rg"].entries()) {
        const group=rows.filter(t=>t.mode===mode), col=i?amber:mint;
        const sum=(m:"total"|"ms")=>group.reduce((n,r)=>n+r[m],0);
        const x=46+572*i;
        text(x,706,(i?"RIPGREP":"LATENTCONTEXT")+"    /    "+group.filter(t=>t.pass).length+" OF 12 EXACT",16,col,700);
        text(x,746,fmt(sum("total"))+" tokens   ·   "+(sum("ms")/1000).toFixed(1)+" s",26,ink,700);
    }
    text(46,781,"Totals count every model turn, including cached prompts. Time includes tool startup, inference and search.",17);
    end("tasks");
}

type Row={name:string,files:number,meanMs:number,textTokens:number,firstMs:number|null};
function navigation() {
    const data=read<Row>("navigation-results");
    const sizes=[64,256,1024,2048,4096];
    start(1130,"Navigation by project size","Generated TypeScript   ·   75 warm lookups per series and size   ·   Both axes are linear","02    /    TOOL PERFORMANCE");
    function panel(y:number,title:string,metric:"meanMs"|"textTokens"|"firstMs",series:Style[],unit:number) {
        const a=97,b=825,h=170;
        const x=(n:number)=>a+n/4096*(b-a);
        const lines=series.map(s=>({s,values:sizes.map(n=>mean(data.filter(r=>r.name===s.key&&r.files===n).map(r=>r[metric]!)))}));
        const step=Math.ceil(Math.max(...lines.flatMap(l=>l.values))/(4*unit))*unit;
        const yy=(n:number)=>y+h-n*h/(4*step);
        text(46,y-47,title,23,ink,700);
        text(1154,y-47,"AT 4,096 FILES",15,dim,700,"end");
        for(let i=0;i<=4;i++) {
            const v=i*step;
            line(a,yy(v),b,yy(v));
            text(a-14,yy(v)+5,fmt(v),15,dim,400,"end");
        }
        for(const n of sizes) {
            line(x(n),y,x(n),y+h);
            text(x(n),y+h+26,fmt(n),15,dim,400,"middle");
        }
        for(const [idx,{s,values}] of lines.entries()) {
            const ly=y+12+idx*43;
            key(861,ly,s);
            text(1154,ly+6,metric==="meanMs"?values.at(-1)!.toFixed(2):fmt(values.at(-1)!),18,s.color,700,"end");
            const pts=values.map((n,i)=>[x(sizes[i]),yy(n)]);
            let d="M"+pts[0].join(" ");
            // Keep curves within adjacent observations. Round joins with
            // monotone cubic Hermite interpolation and zero slopes at extrema.
            const slopes=pts.slice(1).map(([x,y],i)=>(y-pts[i][1])/(x-pts[i][0]));
            const tangent=pts.map((_,i)=>{
                if(!i) return slopes[0];
                if(i===pts.length-1) return slopes[i-1];
                const l=slopes[i-1],r=slopes[i];
                return l*r>0 ? 2*l*r/(l+r) : 0;
            });
            for(let i=1;i<pts.length;i++) {
                const [u,v]=pts[i-1], [xx,z]=pts[i], dx=(xx-u)/3;
                d+=` C${u+dx} ${v+dx*tangent[i-1]} ${xx-dx} ${z-dx*tangent[i]} ${xx} ${z}`;
            }
            svg.push(`<path d="${d}" stroke="${s.color}" stroke-width="3" stroke-dasharray="${s.dash??"none"}" fill="none"/>`);
            pts.forEach(([u,v])=>mark(u,v,s));
        }
    }
    panel(235,"Warm response time (ms)","meanMs",[rg,v40,v41,lc],1);
    panel(535,"Response text (cl100k tokens)","textTokens",[v40,ctx,rg,lc],50);
    panel(835,"First response with indexing (ms)","firstMs",[v40,v41,lc],50);
    text(461,1066,"Files in project",18,ink,600,"middle");
    text(46,1104,"Dots show observed means. Lines guide the eye. Both 4.1 versions returned identical caller text token counts.",17);
    end("navigation");
}
agents();
navigation();
