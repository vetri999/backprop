"""Generic horizontal block visualization engine (no model-specific layout).

Run: python3 visualize.py
Extend: edit visualization_structure.py; leave this engine unchanged.
Use from any Python file: render(blocks, values, output='graph.html')
Arrows represent stage-level flow, not individual mathematical dependencies.
"""
import argparse
import html
import json
import webbrowser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_HTML = ROOT / "transformer_graph.html"

# Shared visual rules; no stage-specific sizes or coordinates.
PAD, GAP, HEADER = 10, 24, 32
NODE_GAP, NODE_H, MIN_NODE_W, MIN_STAGE_H = 8, 46, 82, 212


def esc(value):
    return html.escape(str(value), quote=True)


def shape_label(array):
    return ' × '.join(map(str, array.shape)) if array.ndim else 'scalar'


def payload(array):
    # Retain values and shape; encode non-finite numbers as display strings.
    def convert(v):
        if isinstance(v, float) and not np.isfinite(v):
            return 'NaN' if np.isnan(v) else ('∞' if v > 0 else '−∞')
        return v
    return {'shape': list(array.shape), 'values': [convert(v) for v in array.ravel().tolist()]}


def build_page(blocks, values):
    """Input: ordered block definitions and {variable key: value}. Output: HTML."""
    arrays, data, recipes = {}, {}, {}

    def include(key):
        if key not in values:
            raise ValueError(f'Missing visualization value: {key!r}')
        if key not in arrays:
            arrays[key] = np.asarray(values[key])
            if arrays[key].dtype.kind not in 'biufU':
                raise TypeError(f'Unsupported array type for {key}: {arrays[key].dtype}')
            data[key] = payload(arrays[key])
        return arrays[key]

    def include_indices(indices):
        for index in indices:
            if isinstance(index, dict):
                include(index['key'])
                include_indices(index['indices'])

    def node_layout(spec):
        spec = {'key': spec} if isinstance(spec, str) else spec
        key = spec['key']
        include(key)
        recipe = spec.get('computation')
        if recipe is None:
            # A variable without a producer can still be inspected directly.
            recipe = dict(output=key, label=spec.get('label',key), equation=key,
                          axes=[f'i{i}' for i in range(arrays[key].ndim)],
                          operands={}, trace='{output}')
        result = include(recipe['output'])
        if len(recipe['axes']) != result.ndim:
            raise ValueError(f'Output axes do not match {recipe["output"]}')
        for op in recipe['operands'].values():
            arr = include(op['key'])
            if len(op['indices']) != arr.ndim:
                raise ValueError(f'Operand indices do not match {op["key"]}')
            include_indices(op['indices'])
        recipes[key] = recipe
        label, shape = str(spec.get('label', key)), shape_label(arrays[key])
        kind = spec.get('kind', 'tensor')
        if kind not in ('tensor', 'io'):
            raise ValueError(f'Unknown node kind: {kind}')
        # Conservative text-width estimates prevent clipped names and shapes.
        w = max(MIN_NODE_W, 18 + 8 * len(label), 18 + 7 * len(shape))
        return dict(key=key, label=label, shape=shape, kind=kind, w=w, h=NODE_H)

    def measure(block):
        modes = [k for k in ('node', 'nodes', 'children') if k in block]
        if len(modes) != 1:
            raise ValueError('Each block needs exactly one of node, nodes, children.')
        mode = modes[0]
        if mode == 'node':
            return dict(mode=mode, **node_layout(block['node']))
        name = str(block['name'])
        items = block[mode]
        if not items:
            raise ValueError(f'Empty block: {name!r}')
        title_w = 2 * PAD + 8 * len(name)
        if mode == 'children':
            children = [measure(item) for item in items]
            w = max(title_w, 2*PAD + sum(c['w'] for c in children) + GAP*(len(children)-1))
            h = HEADER + max(c['h'] for c in children) + PAD
            return dict(mode=mode, name=name, children=children, w=w, h=h)
        columns = {}
        for spec in items:
            column = spec.get('column', 0) if isinstance(spec, dict) else 0
            if not isinstance(column, int) or column < 0:
                raise ValueError(f'Invalid column in {name!r}')
            columns.setdefault(column, []).append(node_layout(spec))
        cols = [columns[c] for c in sorted(columns)]
        widths = [max(n['w'] for n in col) for col in cols]
        body_w = sum(widths) + NODE_GAP*(len(cols)-1)
        body_h = max(len(col)*NODE_H + (len(col)-1)*NODE_GAP for col in cols)
        # Center all nodes on the same forward-flow axis, reserving header space.
        h = max(MIN_STAGE_H, body_h + 2*HEADER)
        return dict(mode=mode, name=name, cols=cols, widths=widths,
                    w=max(title_w, 2*PAD + body_w), h=h, body_w=body_w)

    backgrounds, arrows, nodes = [], [], []

    def rect(x, y, w, h, cls, radius=8):
        return f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}"/>'

    def text(x, y, value, cls):
        return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="middle">{esc(value)}</text>'

    def draw_node(n, x, cy, w=None):
        w = n['w'] if w is None else w
        y = cy-NODE_H/2
        nodes.append(f'<g class="variable" data-key="{esc(n["key"])}" role="button" tabindex="0" aria-label="{esc(n["label"])}">'
                     + rect(x, y, w, NODE_H, n['kind'])
                     + text(x+w/2, y+18, n['label'], 'label')
                     + text(x+w/2, y+35, n['shape'], 'shape') + '</g>')

    # Every group shares the same flow axis. Extra header space is above it.
    def above(b):
        if b['mode'] == 'children':
            return HEADER + max(above(c) for c in b['children'])
        return b['h']/2

    def below(b):
        if b['mode'] == 'children':
            return PAD + max(below(c) for c in b['children'])
        return b['h']/2

    def draw_row(items, x, cy):
        for i, item in enumerate(items):
            if i:
                arrows.append(f'<path class="arrow" d="M {x-GAP+2} {cy} H {x-3}" marker-end="url(#arrow)"/>')
            draw(item, x, cy)
            x += item['w'] + GAP

    def draw(b, x, cy):
        mode, w = b['mode'], b['w']
        if mode == 'node':
            draw_node(b, x, cy)
            return
        y, h = cy-above(b), above(b)+below(b)
        backgrounds.append(rect(x, y, w, h, 'layer' if mode == 'children' else 'stage'))
        backgrounds.append(text(x+w/2, y+21, b['name'], 'layer-label' if mode == 'children' else 'category'))
        if mode == 'children':
            children = b['children']
            inner_w = sum(c['w'] for c in children) + GAP*(len(children)-1)
            draw_row(children, x+(w-inner_w)/2, cy)
        else:
            nx = x+(w-b['body_w'])/2
            for col, col_w in zip(b['cols'], b['widths']):
                col_h = len(col)*NODE_H + (len(col)-1)*NODE_GAP
                for i, n in enumerate(col):
                    draw_node(n, nx, cy-col_h/2+NODE_H/2+i*(NODE_H+NODE_GAP), col_w)
                nx += col_w+NODE_GAP

    if not blocks:
        raise ValueError('At least one block is required.')
    layout = [measure(b) for b in blocks]
    margin = 16
    cy = margin + max(above(b) for b in layout)
    width = 2*margin + sum(b['w'] for b in layout) + GAP*(len(layout)-1)
    height = cy + max(below(b) for b in layout) + margin
    draw_row(layout, margin, cy)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" aria-label="Forward flow">
<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7Z" fill="#7a8999"/></marker></defs>
{''.join(backgrounds)}{''.join(arrows)}{''.join(nodes)}</svg>'''
    encoded = json.dumps({"arrays":data,"recipes":recipes}, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    return PAGE.replace('__GRAPH__', svg).replace('__DATA__', encoded)


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Model Graph</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#fff;color:#203044;font:14px system-ui,sans-serif}#graph{height:100vh;overflow:auto;display:flex;align-items:safe center;padding:8px}svg{flex:none;display:block;margin:auto}.layer{fill:#f5f7fa;stroke:#d4dce6}.stage{fill:#fff;stroke:#d4dce6}.category{font-size:12px;font-weight:650;fill:#344256}.layer-label{font-size:15px;font-weight:650;fill:#344256}.tensor{fill:#e8f0ff;stroke:#7797bf}.io{fill:#eaf7ef;stroke:#83ad92}.label{font-size:13px;font-weight:650;fill:#203044}.shape{font-size:11px;fill:#56677b}.arrow{fill:none;stroke:#7a8999;stroke-width:1.6}.variable{cursor:pointer}.variable:hover rect,.variable:focus rect{stroke:#2465a8;stroke-width:2.5}.variable:focus{outline:none}dialog{border:1px solid #d4dce6;border-radius:10px;width:min(95vw,1000px);max-height:85vh;padding:18px}dialog::backdrop{background:#18253655}header{display:flex;align-items:center;justify-content:space-between;gap:16px;position:sticky;top:0;background:white;padding:4px 0 12px}button{font:inherit;cursor:pointer;padding:6px 12px;border:1px solid #b8c7d5;border-radius:5px;background:white}pre{font:12px/1.6 ui-monospace,monospace;white-space:pre;margin:0;overflow:auto}
dialog{width:min(96vw,1600px);max-height:92vh}#equation{font:600 17px ui-monospace,monospace;padding:8px 0 16px}#coordinates{display:flex;gap:12px;margin-bottom:12px}#coordinates input{width:64px;padding:4px;border:1px solid #b8c7d5;border-radius:4px}#computation{display:flex;align-items:center;gap:12px;overflow-x:auto;padding-bottom:10px}.operand{flex:1 0 220px;min-width:0;max-width:600px}.operand-title{font-weight:600;margin-bottom:5px}.slice{font-size:12px;color:#56677b;margin-bottom:4px}.matrix-scroll{max-height:320px;overflow:auto;border:1px solid #d4dce6;border-radius:4px;position:relative}table{border-collapse:collapse;font:11px ui-monospace,monospace;white-space:nowrap}th,td{padding:5px 8px;border:1px solid #e5e9ee;text-align:right}th{background:#f4f6f8;color:#56677b;font-weight:400}.contributor{background:#dceaff;color:#183a67;font-weight:600}.selectable{cursor:pointer}.selectable:hover{outline:2px solid #648bbc;outline-offset:-2px}.equals{font-size:22px;flex:none}#trace{font:12px/1.6 ui-monospace,monospace;overflow-wrap:anywhere;padding:12px 0;white-space:pre-wrap}
</style></head><body><main id="graph">__GRAPH__</main>
<dialog id="viewer"><header><strong id="title"></strong><button id="close">Close</button></header>
<div id="equation"></div><div id="coordinates"></div><div id="computation"></div><div id="trace"></div></dialog>
<script type="application/json" id="variables">__DATA__</script>
<script>
const {arrays:data, recipes}=JSON.parse(document.getElementById('variables').textContent);
const viewer=document.getElementById('viewer');
const $=id=>document.getElementById(id);
let recipe, selected;
const fmt=v=>String(v);
function get(p,idx){return p.values[idx.reduce((n,x,i)=>n*p.shape[i]+x,0)];}
function resolve(indices,env){return indices.map(i=>typeof i==='object' ? get(data[i.key],resolve(i.indices,env)) : i==='*' ? i : typeof i==='string' ? env[i] : i);}
function selectedValues(p,idx){
 const out=[];
 function walk(prefix,d){if(d===idx.length){out.push(get(p,prefix));return;}
   if(idx[d]==='*'){for(let i=0;i<p.shape[d];i++)walk([...prefix,i],d+1);}
   else walk([...prefix,idx[d]],d+1);
 }walk([],0);return out;
}
function coordinateLabel(idx){return '['+idx.map(x=>x==='*'?':':x).join(', ')+']';}
function panel(key,label,match,isOutput=false){
 const p=data[key],s=p.shape,nd=s.length;
 const section=document.createElement('section');section.className='operand';
 const title=document.createElement('div');title.className='operand-title';title.textContent=label+'  ('+(s.join(' × ')||'scalar')+')';section.append(title);
 const slice=match.slice(0,Math.max(0,nd-2)).map(i=>i==='*'?0:i);
 if(slice.length){const sub=document.createElement('div');sub.className='slice';sub.textContent='Slice '+coordinateLabel([...slice,':',':']);section.append(sub);}
 const wrap=document.createElement('div');wrap.className='matrix-scroll';section.append(wrap);
 const table=document.createElement('table');wrap.append(table);
 const rows=nd>=2?s[nd-2]:1,cols=nd?s[nd-1]:1;
 const head=document.createElement('tr');const corner=document.createElement('th');head.append(corner);
 for(let j=0;j<cols;j++){const th=document.createElement('th');th.textContent=j;head.append(th);}table.append(head);
 let first=null;
 for(let i=0;i<rows;i++){
   const tr=document.createElement('tr'),th=document.createElement('th');th.textContent=nd>=2?i:'';tr.append(th);
   for(let j=0;j<cols;j++){
     const idx=nd>=2?[...slice,i,j]:nd===1?[j]:[];
     const cell=document.createElement('td');cell.textContent=fmt(get(p,idx));cell.title=key+coordinateLabel(idx)+' = '+cell.textContent;
     if(idx.every((x,d)=>match[d]==='*'||match[d]===x)){cell.classList.add('contributor');if(!first)first=cell;}
     if(isOutput){cell.tabIndex=0;cell.classList.add('selectable');const choose=()=>{selected=idx;update();};cell.onclick=choose;cell.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose();}};}
     tr.append(cell);
   }table.append(tr);
 }
 if(first)requestAnimationFrame(()=>{if(!wrap.isConnected)return;wrap.scrollTop=Math.max(0,first.offsetTop-36);wrap.scrollLeft=Math.max(0,first.offsetLeft-45);});
 return section;
}
function update(){
 const env=Object.fromEntries(recipe.axes.map((a,i)=>[a,selected[i]]));
 const coords=$('coordinates');coords.replaceChildren();
 recipe.axes.forEach((axis,i)=>{const l=document.createElement('label');l.textContent=axis+' ';const inp=document.createElement('input');inp.type='number';inp.min=0;inp.max=data[recipe.output].shape[i]-1;inp.value=selected[i];inp.setAttribute('aria-label',axis);inp.onchange=()=>{selected[i]=Math.max(0,Math.min(Number(inp.max),Math.trunc(Number(inp.value)||0)));update();};l.append(inp);coords.append(l);});
 const content=$('computation');content.replaceChildren();
 const terms={output:fmt(get(data[recipe.output],selected))};
 let shown=0;
 for(const [name,op] of Object.entries(recipe.operands)){
   const idx=resolve(op.indices,env),vals=selectedValues(data[op.key],idx);
   terms[name]=idx.includes('*')?'['+vals.map(fmt).join(', ')+']':fmt(vals[0]);
   if(op.show!==false){
     if(shown>0 && recipe.operators?.[shown-1]){const sign=document.createElement('div');sign.className='equals';sign.textContent=recipe.operators[shown-1];content.append(sign);}
     content.append(panel(op.key,op.label,idx));shown++;
   }
 }
 if(content.childElementCount){const sign=document.createElement('div');sign.className='equals';sign.textContent='=';content.append(sign);}
 content.append(panel(recipe.output,recipe.label,selected,true));
 const formula=recipe.trace.replace(/\{([^}]+)\}/g,(_,k)=>terms[k]??env[k]??'?');
 $('trace').textContent=recipe.label+coordinateLabel(selected)+' = '+formula+(recipe.trace==='{output}'?'':' = '+terms.output);
}
function openNode(node){
 recipe=recipes[node.dataset.key];selected=data[recipe.output].shape.map(()=>0);
 $('title').textContent=node.getAttribute('aria-label');$('equation').textContent=recipe.equation;
 viewer.showModal();update();
}
document.querySelectorAll('.variable').forEach(node=>{
 node.addEventListener('click',()=>openNode(node));
 node.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();openNode(node);}});
});
$('close').addEventListener('click',()=>viewer.close());
</script></body></html>'''


def render(blocks, values, output=OUT_HTML, open_browser=True):
    """Write a standalone offline HTML graph and optionally open it."""
    path = Path(output).resolve()
    path.write_text(build_page(blocks, values), encoding='utf-8')
    if open_browser:
        webbrowser.open(path.as_uri())
    return path


def main():
    # CLI adapter only. The engine above has no dependency on VinciGPT.
    from visualization_structure import SNAPSHOT, load_structure
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=SNAPSHOT)
    parser.add_argument('--output', type=Path, default=OUT_HTML)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    if not args.snapshot.exists():
        raise SystemExit('Run python3 transformer.py first.')
    blocks, values = load_structure(args.snapshot)
    print('Saved:', render(blocks, values, args.output, not args.no_open))


if __name__ == '__main__':
    main()
