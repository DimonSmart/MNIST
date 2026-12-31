"""Render a compact, truthful topology diagram from a frozen best.json."""
import argparse, json, pathlib, subprocess
from collections import Counter

p=argparse.ArgumentParser()
p.add_argument("best", type=pathlib.Path)
p.add_argument("output", type=pathlib.Path)
p.add_argument("--detail", action="store_true", help="Show the digit with the largest reachable hidden subgraph")
args=p.parse_args()
best=json.loads(args.best.read_text()); graph=best["genome"]
n=graph["inputCount"]; assert n==784
nodes={v["id"]:v for v in graph["nodes"]}; outputs=list(range(n,n+10))
reachable=set()
def visit(i):
    if i<n or i in reachable:return
    reachable.add(i)
    for link in nodes[i]["inputs"]:visit(link["source"])
for i in outputs:visit(i)
full_reachable=reachable.copy()
full_links=sum(len(nodes[i]["inputs"]) for i in reachable)
assert len(full_reachable)==best["activeNeurons"] and full_links==best["activeLinks"]
if args.detail:
    subgraphs={}
    for i in outputs:
        reachable=set()
        visit(i)
        subgraphs[i]=reachable.copy()
    selected=max(outputs,key=lambda i:(sum(l["source"]>=n for j in subgraphs[i]-{i} for l in nodes[j]["inputs"]),len(subgraphs[i]),-i))
    outputs=[selected]
    reachable=subgraphs[selected]
hidden=sorted(reachable-set(outputs))
links=sum(len(nodes[i]["inputs"]) for i in reachable)

used={link["source"] for i in reachable for link in nodes[i]["inputs"] if link["source"]<n}
direct=sum(l["source"]<n for i in outputs for l in nodes[i]["inputs"])
counts=Counter(nodes[i]["activation"] for i in hidden)
lines=['digraph Model {',
       'graph [rankdir=LR, bgcolor="white", pad=.15, nodesep=.13, ranksep=.55, fontname="DejaVu Sans", fontsize=15, labelloc=t, label="Actual evolved graph — direct pixel-to-output links hidden"];',
       'node [fontname="DejaVu Sans", fontsize=9, style=filled, shape=box, color="#b4c5d3", fillcolor="#e8f1f3", margin=".06,.03"];',
       'edge [arrowsize=.45, penwidth=.8, color="#8597a8", fontname="DejaVu Sans", fontsize=7];',
       f'pixels [label="784 pixel inputs\\n{len(used)} used\\n(aggregated in this view)",fillcolor="#f5f2e8",shape=box];',
       '{rank=source;pixels;}']
for i in hidden:
    v=nodes[i]
    count=sum(l["source"]<n for l in v["inputs"])
    label=f'N{i}\\n{count} pixels'
    lines.append(f'n{i} [label="{label}"];')
    if count:lines.append(f'pixels -> n{i} [color="#b6c4ca",arrowhead=none,style=dotted];')
for i in outputs:
    count=sum(l["source"]<n for l in nodes[i]["inputs"])
    lines.append(f'n{i} [label="Digit {i-n}\\n{count} direct",fillcolor="#e5eef7"];')
lines.append('{rank=sink;'+';'.join(f'n{i}' for i in outputs)+';}')
for i in sorted(reachable):
    for l in nodes[i]["inputs"]:
        j=l["source"]
        if j>=n:
            col="#2563a6" if l["weight"]>=0 else "#a84d4d"
            style="solid" if l["weight"]>=0 else "dashed"
            lines.append(f'n{j} -> n{i} [color="{col}",style={style}];')
lines.append('}')
subprocess.run(["dot","-Tpng","-Gdpi=155","-o",str(args.output)],input="\n".join(lines).encode(),check=True)
print(json.dumps({"digits":[i-n for i in outputs],"active":len(reachable),"hidden":len(hidden),"links":links,"used_pixels":len(used),"direct_pixel_output":direct,"hidden_to_hidden":sum(l["source"]>=n for i in hidden for l in nodes[i]["inputs"]),"hidden_to_output":sum(l["source"]>=n for i in outputs for l in nodes[i]["inputs"]),"activations":counts},indent=2))
