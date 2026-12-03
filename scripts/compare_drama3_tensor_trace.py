"""Compare the first prefill / first-frame tensor traces before sampling diverges."""
import sys,json,re
from pathlib import Path
root=Path(sys.argv[1])
rx=re.compile(r"TENSOR_TRACE stage=(\S+) index=(\d+) count=(\d+) hash=([a-f0-9]+) nonfinite=(\d+) sum=(\S+) square=(\S+) samples=([a-f0-9,]*)")
takes={}
for d in sorted(root.glob("creator-01-conditioned-deterministic-*")):
    name=d.name.split("deterministic-",1)[1].rsplit("-",1)[0]
    path=d/"diagnostics/mw3-file-mapped.log"
    if not path.exists():continue
    traces={}
    for m in rx.finditer(path.read_text(errors="replace")):
        stage,index,count,hash_,bad,total,square,samples=m.groups()
        key=f"{stage}:{index}"
        if key in traces:raise ValueError(f"Duplicate trace {name} {key}")
        traces[key]={"count":int(count),"hash":hash_,"nonfinite":int(bad),"sum":total,"square":square,"samples":samples}
    takes[name]=traces
pairs=[]
for script in ("mw3","gaming"):
    a=takes.get(script+"-portable-a",{})
    b=takes.get(script+"-portable-b",{})
    missing=[k for k in set(a)|set(b) if k not in a or k not in b]
    first=next((k for k in a if k in b and a[k]!=b[k]),None)
    necessary=["head_embedding:0","head_hidden:0","rest_embedding:0","rest_hidden:0","first_hidden:0","main_logits:0"]
    complete=all(k in a and k in b for k in necessary) and any(k.startswith("residual_logits:") for k in a) and not missing
    pairs.append({"script":script,"complete":complete,"first_difference":first,"missing":sorted(missing),"matches":len(a) if first is None and complete else None,"a":a.get(first),"b":b.get(first)})
report={"comparisons":pairs,"traces":takes,"note":"First-frame residual logits after a different selected residual are not conditioned on identical prior codes. Fingerprints are diagnostic, not exact tensor dumps."}
(root/"tensor-trace-comparison.json").write_text(json.dumps(report,indent=2))
print(json.dumps(pairs,indent=2))
if not all(p["complete"] for p in pairs):raise SystemExit("Incomplete tensor diagnostics")
if any(p["first_difference"] is not None for p in pairs):raise SystemExit("Tensor divergence remains")
