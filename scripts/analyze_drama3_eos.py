"""Report per-frame EOS rank and repeated semantic IDs around quiet spans."""
import json,re,sys
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1])
d=root/"diagnostics"
p=json.loads((d/"pacing.json").read_text())
log=(d/"mw3-file-mapped.log").read_text(errors="replace")
pattern=r"EOS_TRACE frame=(\d+) selected=(-?\d+) eos=(-?\d+) rank=(\d+) gap=([0-9.]+)"
frames=[dict(frame=int(a),selected=int(b),eos=int(c),rank=int(e),gap=float(f)) for a,b,c,e,f in re.findall(pattern,log)]
if not frames: raise RuntimeError("No EOS trace")
if len(p["chunks"])!=1: raise RuntimeError("This comparison expects exactly one text chunk")
assert all(r["frame"]==i for i,r in enumerate(frames))
sr=p["audio"]["raw"]["sample_rate"]
def summarize(part):
    if not part:return {}
    c=Counter(r["selected"] for r in part)
    return {"frames":len(part),"minimum_eos_rank":min(r["rank"] for r in part),"rank_one_frames":sum(r["rank"]==1 for r in part),"top_30_frames":sum(r["rank"]<=30 for r in part),"most_common_semantic_ids":c.most_common(5),"selected_eos":any(r["selected"]==r["eos"] for r in part)}
gaps=[]
for g in p["audio"]["raw"]["gaps"]:
    selected=[r for r in frames if g["start_seconds"] <= r["frame"]*2048/sr < g["end_seconds"]]
    gaps.append({**g,"tokens":summarize(selected)})
result={"all":summarize(frames),"quiet_intervals":gaps,"last_1s":summarize(frames[-round(sr/2048):]),"note":"Raw rank does not include top-p filtering or repeat redrawing. Quiet spans describe waveform energy, not semantic correctness.","frames":frames}
(d/"eos-trace.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!="frames"},indent=2))
