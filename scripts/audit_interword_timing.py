"""Measure short inter-word pauses on unchanged WAVs, using independent phone/word alignment."""
import argparse, json, re, math, shutil
from pathlib import Path
from statistics import median

def script_words(text):
    text=text.lower().replace("’","'")
    text=re.sub(r"\bm\s*w\s*(?:3|three)\b","m w three",text)
    text=re.sub(r"\b3\b","three",text)
    text=re.sub(r"\b5\b","five",text)
    matches=list(re.finditer(r"[a-z]+(?:'[a-z]+)*",text))
    result=[]
    for i,m in enumerate(matches):
        tail=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)]
        boundary="sentence" if re.search(r"[.!?]",tail) else "clause" if re.search(r"[,;:—–]",tail) else "within_phrase"
        result.append((m.group(),boundary))
    return result

def canonical(s):
    return re.sub("[^a-z]","",s.lower())

def boundary_map(expected, aligned):
    # Compare exact normalized characters, permitting aligner contraction splits.
    source="".join(canonical(w) for w,_ in expected)
    target="".join(canonical(w[2]) for w in aligned)
    if not source or source!=target:
        raise ValueError("aligned words do not match normalized script")
    pos=0; boundaries={}
    for word,kind in expected:
        pos+=len(canonical(word))
        boundaries[pos]=kind
    pos=0; kinds=[]
    for _,_,word in aligned[:-1]:
        pos+=len(canonical(word))
        kinds.append(boundaries.get(pos,"within_word"))
    return kinds

def stats(values):
    values=sorted(values)
    if not values:return {"n":0,"median_ms":None,"p90_ms":None,"max_ms":None,"mad_ms":None}
    m=median(values)
    q=(len(values)-1)*.9
    lo=int(q); hi=min(lo+1,len(values)-1)
    return {"n":len(values),"median_ms":round(m,1),"p90_ms":round(values[lo]+(q-lo)*(values[hi]-values[lo]),1),"max_ms":round(values[-1],1),"mad_ms":round(median(abs(v-m) for v in values),1)}

def gaps_for(words,kinds,quiet):
    results=[]
    for i,((a,b,left),(c,d,right)) in enumerate(zip(words,words[1:])):
        if c<b-.001:raise ValueError("overlapping word intervals")
        duration=max(0.,c-b)
        overlaps=[max(0.,min(c,y)-max(b,x)) for x,y in quiet]
        results.append({"after":left,"before":right,"kind":kinds[i],"start_s":b,"end_s":c,
                        "gap_ms":round(duration*1000,1),"quiet_ms":round(sum(overlaps)*1000,1),
                        "longest_contiguous_quiet_ms":round(max(overlaps,default=0)*1000,1)})
    return results

def summarize(gaps):
    within=[g for g in gaps if g["kind"]=="within_phrase"]
    vals=[g["gap_ms"] for g in within]
    bins=[(0,50),(50,100),(100,150),(150,200),(200,250),(250,float("inf"))]
    return {"within_phrase":stats(vals),
            "counts_by_gap_ms":{f"{lo}-{hi if math.isfinite(hi) else 'plus'}":sum(lo<=v<hi for v in vals) for lo,hi in bins},
            "adjacent_gap_change":stats([abs(b["gap_ms"]-a["gap_ms"]) for a,b in zip(gaps,gaps[1:]) if a["kind"]==b["kind"]=="within_phrase"]),
            "review_candidates":[g for g in within if g["gap_ms"]>=50 and g["longest_contiguous_quiet_ms"]>=30],
            "all_boundaries":gaps}

def quiet_intervals(path):
    import numpy as np
    import soundfile as sf
    x,sr=sf.read(path,always_2d=True)
    if not len(x) or not np.isfinite(x).all():raise ValueError("invalid audio")
    hop=max(1,round(.005*sr)); n=len(x)//hop
    if not n:raise ValueError("audio too short")
    rms=np.sqrt(np.mean(x[:n*hop].reshape(n,hop,-1)**2,axis=(1,2)))
    db=20*np.log10(np.maximum(rms,1e-10))
    threshold=min(-35.,float(np.percentile(db,90))-28.)
    edges=np.flatnonzero(np.diff(np.r_[False,db<=threshold,False].astype(int)))
    return [(a*hop/sr,b*hop/sr) for a,b in zip(edges[::2],edges[1::2])],threshold,len(x)/sr

def prepare(root, corpus, out):
    manifest={}; rejected=[]
    for p in sorted(root.rglob("release-validation.json")):
        if p.parent.name!="diagnostics":continue
        d=p.parent.parent
        try:
            r=json.loads(p.read_text())
            if not r.get("exact_transcript") or not r.get("asr_passed"):
                raise ValueError("independent exact transcript verification required")
            expected=r["expected"]
            words=script_words(expected)
            if not words:raise ValueError("empty script")
            name=d.name
            if name in manifest:raise ValueError("duplicate take name")
            wav=d/"raw/mw3.wav"
            if not wav.is_file():raise ValueError("missing raw WAV")
            folder=corpus/name;folder.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(wav,folder/"take.wav")
            (folder/"take.lab").write_text(" ".join(w for w,_ in words)+"\n")
            manifest[name]={"expected":expected,"wav":str(wav),"asr_words":r.get("words",[])}
        except Exception as e:rejected.append({"take":str(d),"reason":str(e)})
    out.mkdir(parents=True,exist_ok=True)
    (out/"manifest.json").write_text(json.dumps({"takes":manifest,"rejected":rejected},indent=2))
    if not manifest:raise SystemExit("No independently verified takes")

def report(aligned,out):
    from praatio import textgrid
    manifest=json.loads((out/"manifest.json").read_text())
    results={}; errors={}
    silence={"","sil","sp","<eps>"}
    for name,r in manifest["takes"].items():
        try:
            grid=textgrid.openTextgrid(str(aligned/name/"take.TextGrid"),includeEmptyIntervals=True)
            def tier(suffix):
                names=[n for n in grid.tierNames if n.lower().endswith(suffix)]
                if len(names)!=1:raise ValueError("missing or ambiguous "+suffix+" tier")
                return [(float(a),float(b),str(v)) for a,b,v in grid.getTier(names[0]).entries if v.strip().lower() not in silence]
            words=tier("words"); phones=tier("phones")
            if not words or not phones or any(v.lower() in {"spn","<unk>","<oov>"} for _,_,v in words+phones):
                raise ValueError("empty alignment or unknown pronunciation")
            kinds=boundary_map(script_words(r["expected"]),words)
            quiet,threshold,duration=quiet_intervals(Path(r["wav"]))
            if words[-1][1]>duration+.03:raise ValueError("alignment exceeds raw waveform")
            g=gaps_for(words,kinds,quiet)
            phone_groups={}
            for a,b,v in phones:phone_groups.setdefault(v,[]).append((b-a)*1000)
            results[name]={"script":r["expected"],"duration_s":duration,"threshold_dbfs":threshold,
                          "words":[{"word":v,"start_s":a,"end_s":b,"duration_ms":round((b-a)*1000,1)} for a,b,v in words],
                          "phones":[{"phone":v,"start_s":a,"end_s":b,"duration_ms":round((b-a)*1000,1)} for a,b,v in phones],
                          "phone_duration_by_label":{k:stats(v) for k,v in phone_groups.items()},**summarize(g)}
        except Exception as e:errors[name]=str(e)
    pairs=[]
    names=list(results)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            x,y=results[a],results[b]
            if script_words(x["script"])!=script_words(y["script"]):continue
            ga,gb=x["all_boundaries"],y["all_boundaries"]
            if [(g["after"],g["before"]) for g in ga]!=[(g["after"],g["before"]) for g in gb]:continue
            pairs.append({"a":a,"b":b,"within_phrase_absolute_gap_difference":stats([abs(p["gap_ms"]-q["gap_ms"]) for p,q in zip(ga,gb) if p["kind"]=="within_phrase"]),
                          "word_absolute_duration_difference":stats([abs(p["duration_ms"]-q["duration_ms"]) for p,q in zip(x["words"],y["words"])])})
    result={"takes":results,"errors":errors,"rejected":manifest["rejected"],"matched_pairs":pairs,
            "limitations":"Forced alignment is an estimate, not manual ground truth. Quiet stop closures, breaths and natural emphasis are not automatically defects. No matched official demo reference is currently supplied. No audio edited; no quality promotion."}
    (out/"microtiming.json").write_text(json.dumps(result,indent=2))
    rows=["# Inter-word and phone timing","", "| Take | 50–99 ms | 100–149 ms | 150–199 ms | 200–249 ms | 250+ ms | P90 | Review candidates |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in results.items():
        b=r["counts_by_gap_ms"]
        rows.append("| "+name+" | "+" | ".join(str(b[k]) for k in ("50-100","100-150","150-200","200-250","250-plus"))+f" | {r['within_phrase']['p90_ms']} | {len(r['review_candidates'])} |")
    rows+=["",f"Alignment failures: {len(errors)}; rejected input takes: {len(manifest['rejected'])}.",result["limitations"]]
    (out/"microtiming.md").write_text("\n".join(rows)+"\n")
    print("\n".join(rows))
    if errors or not results:raise SystemExit("Incomplete phoneme alignment")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare");a.add_argument("root",type=Path);a.add_argument("corpus",type=Path);a.add_argument("out",type=Path)
    b=sub.add_parser("report");b.add_argument("aligned",type=Path);b.add_argument("out",type=Path)
    args=p.parse_args()
    if args.command=="prepare":prepare(args.root,args.corpus,args.out)
    else:report(args.aligned,args.out)
