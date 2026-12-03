"""Find quiet runs hidden inside forced-aligned words. Read-only diagnostic."""
import argparse,json,math
from pathlib import Path
from audit_interword_timing import quiet_intervals,stats

def classify(quiet,words,phones,gaps,duration):
    rows=[]
    for a,b in quiet:
        a,b=float(a),float(b)
        ms=(b-a)*1000
        if ms<49.9:continue
        overlap=lambda x,y:max(0.,min(b,y)-max(a,x))
        occupied=[{"word":w["word"],"overlap_ms":round(overlap(w["start_s"],w["end_s"])*1000,1)} for w in words if overlap(w["start_s"],w["end_s"])>0]
        phonetic=[{"phone":p["phone"],"overlap_ms":round(overlap(p["start_s"],p["end_s"])*1000,1)} for p in phones if overlap(p["start_s"],p["end_s"])>0]
        nearest=min(gaps,key=lambda g:max(g["start_s"]-b,a-g["end_s"],0.),default=None)
        distance=max(nearest["start_s"]-b,a-nearest["end_s"],0.) if nearest else math.inf
        if b<=words[0]["start_s"]+.01 or a<=.005:kind="leading"
        elif a>=words[-1]["end_s"]-.01 or b>=duration-.01:kind="trailing"
        elif distance<=.025:kind=nearest["kind"]
        else:kind="inside_word"
        covered=sum(w["overlap_ms"] for w in occupied)
        rows.append({"start_s":a,"end_s":b,"quiet_ms":round(ms,1),"kind":kind,"aligned_word_overlap_ms":round(covered,1),
                     "nearest_boundary":{k:nearest[k] for k in ("after","before","kind","gap_ms")} if nearest else None,
                     "distance_to_boundary_ms":round(distance*1000,1) if nearest else None,"words":occupied,"phones":phonetic,
                     "hidden_in_alignment":bool(covered>=.5*ms)})
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("collection",type=Path);p.add_argument("timing",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data=json.loads(a.timing.read_text());results={};errors={}
    for name,r in data["takes"].items():
        try:
            paths=list(a.collection.rglob(name+"/raw/mw3.wav"))
            if len(paths)!=1:raise ValueError("missing or ambiguous raw waveform")
            quiet,threshold,duration=quiet_intervals(paths[0])
            threshold,duration=float(threshold),float(duration)
            if abs(duration-r["duration_s"])>.001:raise ValueError("waveform duration mismatch")
            rows=classify(quiet,r["words"],r["phones"],r["all_boundaries"],duration)
            internal=[v for v in rows if v["kind"] not in ("leading","trailing")]
            candidates=[v for v in internal if v["kind"] in ("inside_word","within_word","within_phrase")]
            hidden=[v for v in candidates if v["hidden_in_alignment"]]
            hard=[v for v in internal if v["quiet_ms"]>750]
            results[name]={"threshold_dbfs":threshold,"all_quiet_runs":rows,"internal_quiet":stats([v["quiet_ms"] for v in internal]),
                           "short_review_candidates":sum(50<=v["quiet_ms"]<250 for v in candidates),"hidden_candidates":hidden,
                           "long_internal_quiet":hard,"raw_signal_reject":bool(hard)}
        except Exception as e:errors[name]=str(e)
    result={"takes":results,"errors":errors,"note":"Review candidates include natural consonant closures and breaths. The 750 ms internal quiet rule mirrors the existing signal gate; do not treat shorter quiet runs as automatically unnatural. No audio modifications."}
    (a.out/"hidden-quiet.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    lines=["# Waveform quiet intervals independent of alignment gaps","","| Take | Short review candidates | Hidden in word spans | Long internal quiet | Maximum internal quiet (ms) |","|---|---:|---:|---:|---:|"]
    for name,r in results.items():lines.append(f"| {name} | {r['short_review_candidates']} | {len(r['hidden_candidates'])} | {len(r['long_internal_quiet'])} | {r['internal_quiet']['max_ms']} |")
    lines+=["",f"Analyzed {len(results)}/{len(data['takes'])}. Errors: {len(errors)}.",result["note"]]
    (a.out/"hidden-quiet.md").write_text("\n".join(lines)+"\n");print("\n".join(lines))
    if errors or not results:raise SystemExit("Incomplete waveform audit")
if __name__=="__main__":main()
