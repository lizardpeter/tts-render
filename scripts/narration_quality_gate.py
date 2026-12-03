"""Reject defective narration before publication. Keep raw diagnostic outputs."""
import json,sys
from pathlib import Path
def assess(d, max_internal=0.75, max_tail=0.65, max_lead=0.65):
    issues=[]
    if d.get("termination")!="natural": issues.append("generation did not stop naturally")
    if not d.get("sample_count_matches"): issues.append("sample accounting mismatch")
    raw=d.get("audio",{}).get("raw",{})
    if not 1<=raw.get("seconds",0)<=25: issues.append("duration outside short-narration bounds")
    if len(d.get("chunks",[]))!=1: issues.append("unexpected short-script split")
    for g in raw.get("gaps",[]):
        limit={"internal":max_internal,"trailing":max_tail,"leading":max_lead}.get(g["kind"])
        if limit is not None and g["seconds"]>limit:
            issues.append(f"{g['kind']} quiet interval {g['seconds']:.3f}s > {limit}s")
    return {"passed":not issues,"issues":issues,"note":"Signal-level gate only. Transcript accuracy and voice/prosody still require independent verification."}
if __name__=="__main__":
    path=Path(sys.argv[1])/"diagnostics"
    result=assess(json.loads((path/"pacing.json").read_text()))
    (path/"quality-gate.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    sys.exit(0 if result["passed"] else 1)
