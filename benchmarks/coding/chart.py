"""Generate the README graphic and a self-contained, filterable report."""
import json
from pathlib import Path
from html import escape

HERE = Path(__file__).parent
rows = [json.loads(row) for row in (HERE / 'results.jsonl').read_text().splitlines()]
methods = [
    ('latent', 'Latent Context', '#51e1b5', 'circle'),
    ('rg', 'ripgrep', '#64afff', 'square'),
    ('index', 'Code Index MCP', '#ffbc57', 'diamond'),
    ('ast', 'ast-grep MCP', '#c19aff', 'triangle'),
]
models = {'': 'All models', 'qwen': 'Qwen3 4B', 'coder': 'Qwen2.5 Coder 3B', 'lfm': 'LFM2.5 1.2B'}
projects = {'': 'Both projects', 'date-fns': 'date-fns', 'es-toolkit': 'es-toolkit'}
white, muted, border = '#f5f5f5', '#ababab', '#303030'
assert len(rows) == len({(r['model'], r['task'], r['tool']) for r in rows}) == 48
assert all(r['total'] == r['input'] + r['output'] for r in rows)


def mark(x, y, color, shape):
    body = {
        'circle': '<circle r="7"/>',
        'square': '<rect x="-6" y="-6" width="12" height="12" rx="1"/>',
        'diamond': '<path d="M0 -9 L9 0 0 9 -9 0Z"/>',
        'triangle': '<path d="M0 -8 L8 7 -8 7Z"/>'
    }[shape]
    return f'<g transform="translate({x:.2f} {y})" fill="{color}" stroke="#080808" stroke-width="1.5">{body}</g>'


def chart(model, project):
    data = [r for r in rows if (not model or r['model'] == model) and (not project or r['project'] == project)]
    grouped = [[r for r in data if r['tool'] == k] for k, *_ in methods]
    n = len(grouped[0])
    assert n and all(len(g) == n for g in grouped)
    title = 'Two-file repairs'
    meta = (models[model] if model else '3 models') + '   /   ' + (project or '2 repositories') + f'   /   {len(data)} attempts'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="488" viewBox="0 0 1120 488" role="img" aria-label="{title} · {meta}">',
           '<rect x="1" y="1" width="1118" height="486" rx="18" fill="#080808" stroke="#333"/>',
           '<g font-family="Geist, Inter, Arial, sans-serif">']
    put = out.append

    def text(x, y, value, size=17, fill=muted, weight=400, anchor='start', mono=False):
        font = ' font-family="Geist Mono, SFMono-Regular, Consolas, monospace"' if mono else ''
        put(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-weight="{weight}" font-size="{size}"{font}>{escape(str(value))}</text>')

    text(32, 54, title, 30, white, 600)
    text(1086, 51, meta, 17, muted, 400, 'end')
    put('<path d="M1 83H1119M1 419H1119" stroke="#383838"/>')
    text(33, 125, 'Search tool', 18, white, 500)
    text(1036, 125, 'Passed', 18, white, 500, 'middle')
    for i, (_, label, color, shape) in enumerate(methods):
        y = 172 + i*60
        put(mark(42, y, color, shape))
        text(63, y+6, label, 18, white, 500)
        text(1036, y+6, f"{sum(r['passed'] for r in grouped[i])}/{n}", 18, white, 400, 'middle', True)

    for x, key, label, divisor in [(267, 'total', 'Model tokens', 1), (634, 'ms', 'Elapsed time (s)', 1000)]:
        text(x, 125, label, 18, white, 500)
        values = [sum(r[key] for r in g)/divisor for g in grouped]
        step = next(s for s in [1,2,4,5,10,15,20,25,30,50,100,150,200,250,300,400,500,750,1000,1500,2000,2500,5000,10000] if s*4 >= max(values))
        for tick in range(5):
            pos = x + tick*56
            put(f'<path d="M{pos} 146V371" stroke="{border}" stroke-dasharray="3 4"/>')
            text(pos, 394, f'{step*tick:,}', 14, muted, 400, 'middle', True)
        for i, ((_, _, color, shape), value) in enumerate(zip(methods,values)):
            y = 172 + i*60
            end = x + 56*value/step
            put(f'<path d="M{x} {y}h224" stroke="#212121" stroke-width="3"/>')
            put(f'<path d="M{x} {y}H{end:.2f}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')
            put(mark(end, y, color, shape))
            text(x+320, y+6, f'{value:,.0f}' if key=='total' else f'{value:.2f}', 18, color, 500, 'end', True)
    text(32, 460, 'Totals include retries and failed repairs.', 17)
    text(1086, 460, 'Each pass requires both fixes.', 17, muted, 400, 'end')
    put('</g></svg>')
    return '\n'.join(out)


(HERE / 'agents.svg').write_text(chart('', '')+'\n')
page = ['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Latent Context · Agent benchmark</title>
<style>body{color-scheme:dark;background:#000;color:#eee;font:16px/1.6 system-ui;margin:6vh auto;padding:0 4vw;max-width:1120px}
h1{font-size:clamp(24px,4vw,36px);letter-spacing:-.04em}p{color:#aaa}label{display:inline-grid;margin:0 18px 22px 0;color:#bbb;font-size:14px}
select{font:inherit;background:#111;border:1px solid #444;color:white;border-radius:7px;padding:8px 14px}
div{overflow:auto}svg{width:100%;height:auto;min-width:800px}a{color:#70baff}</style>
<h1>Agent benchmark</h1>''']
for key, opts in [('model', models), ('project', projects)]:
    page.append(f'<label>{key.title()}<select id="{key}">' + ''.join(f'<option value="{k}">{v}</option>' for k,v in opts.items())+'</select></label>')
page.append('<div aria-live="polite">')
for m in models:
    for p in projects:
        page.append(f'<section data-m="{m}" data-p="{p}"'+(' hidden' if m or p else '')+'>'+chart(m,p)+'</section>')
page.append('''</div><p>Four seeded tasks on date-fns and es-toolkit. Each agent searched for named functions, submitted two expressions and could retry once. The clock includes startup, model turns, search, patching and tests. The model was already loaded. Each combination ran once.</p>
<a href="https://github.com/Master0fFate/LatentContext-MCP/tree/v4.2.0/benchmarks">Methods and raw results ↗</a>
<script>function render(){for(const el of document.querySelectorAll('section')) el.hidden=el.dataset.m!==document.querySelector('#model').value||el.dataset.p!==document.querySelector('#project').value}document.addEventListener('change',render);render()</script>''')
(HERE / 'report.html').write_text('\n'.join(page))
