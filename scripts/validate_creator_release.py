"""Unedited audio validation: independent ASR and word timing, no forced alignment."""
import argparse,json,math,re
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

def tokens(t):
    t=t.lower().replace("’","'").replace("'","")
    t=re.sub(r"\bm\s*w\s*(three|3)\b","mw3",t)
    t=re.sub(r"\bmodern warfare three\b","modern warfare 3",t)
    t=re.sub(r"\b5\b","five",t)
    return re.findall(r"[a-z0-9]+",t)
def edit(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]
def distribution(vals):
    return {"count":len(vals),"median_ms":round(float(np.median(vals))*1000,1) if vals else None,"p90_ms":round(float(np.percentile(vals,90))*1000,1) if vals else None,"max_ms":round(max(vals)*1000,1) if vals else None}
def analyze(d,model):
    p=d/"raw/mw3.wav"
    gate=json.loads((d/"diagnostics/quality-gate.json").read_text())
    pace=json.loads((d/"diagnostics/pacing.json").read_text())
    x,sr=sf.read(p,dtype="float32",always_2d=True)
    g=math.gcd(sr,16000)
    audio=resample_poly(x.mean(axis=1),16000//g,sr//g).astype(np.float32)
    seg,_=model.transcribe(audio,language="en",beam_size=5,condition_on_previous_text=False,word_timestamps=True)
    seg=list(seg)
    recognized=" ".join(s.text.strip() for s in seg)
    expected=(d/"scripts.txt").read_text().strip()
    a,b=tokens(expected),tokens(recognized)
    wer=edit(a,b)/max(1,len(a))
    timed=[{"word":w.word.strip(),"start":float(w.start),"end":float(w.end),"confidence":float(w.probability)} for s in seg for w in (s.words or []) if w.word.strip()]
    # This is a diagnostic estimate from Whisper, not phoneme-level ground truth.
    gaps=[]
    quiet=pace["audio"]["raw"]["gaps"]+pace["audio"]["raw"].get("short_quiet_intervals",[])
    for left,right in zip(timed,timed[1:]):
        gap=max(0.,right["start"]-left["end"])
        boundary=bool(re.search(r'[.!?]["\']?$',left["word"]))
        clause=bool(re.search(r'[,;:]["\']?$',left["word"]))
        overlaps=[q for q in quiet if q["kind"]=="internal" and q["end_seconds"]>left["end"] and q["start_seconds"]<right["start"]]
        gaps.append({"after":left["word"],"before":right["word"],"gap_ms":round(1000*gap,1),"kind":"sentence" if boundary else "clause" if clause else "within_phrase","confidence":min(left["confidence"],right["confidence"]),"overlapping_quiet":overlaps})
    # Only flag substantial, confident pauses inside a recognized phrase. Human review is still necessary.
    flagged=[v for v in gaps if v["kind"]=="within_phrase" and v["gap_ms"]>=250 and v["confidence"]>=.6]
    within=[v["gap_ms"]/1000 for v in gaps if v["kind"]=="within_phrase" and v["confidence"]>=.6]
    asr=bool(seg) and wer<=.05 and all(s.avg_logprob>=-1 and s.no_speech_prob<=.6 for s in seg)
    result={"name":d.name,"expected":expected,"recognized":recognized,"wer":wer,"exact_transcript":a==b,"asr_passed":asr,"signal_passed":gate["passed"],"natural_eos":pace["termination"]=="natural","sample_count_matches":pace["sample_count_matches"],"duration_seconds":len(x)/sr,"longest_internal_quiet_seconds":pace["audio"]["raw"]["longest_internal_quiet_seconds"],"within_phrase_gaps":distribution(within),"flagged_within_phrase":flagged,"words":timed,"gaps":gaps,"human_listening_verified":False}
    result["automatic_pass"]=asr and gate["passed"] and result["natural_eos"] and result["sample_count_matches"]
    (d/"diagnostics/release-validation.json").write_text(json.dumps(result,indent=2))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--expected",type=int,required=True)
    parser.add_argument("--prefix",required=True)
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    model=WhisperModel("small.en",device="cpu",compute_type="int8",cpu_threads=4)
    results=[]
    for d in sorted(args.root.glob(args.prefix+"*")):
        if not d.is_dir(): continue
        try:
            results.append(analyze(d,model))
        except Exception as exc:
            results.append({"name":d.name,"automatic_pass":False,"natural_eos":False,"error":repr(exc)})
    passed=sum(r["automatic_pass"] for r in results)
    eos=sum(r["natural_eos"] for r in results)
    flagged=sum(len(r.get("flagged_within_phrase",[])) for r in results)
    # All expected recordings must pass; no cherry-picking or dropping failed jobs.
    ready=len(results)==args.expected and passed==args.expected and eos==args.expected
    report={"expected":args.expected,"received":len(results),"automatic_pass":passed,"natural_eos":eos,"flagged_within_phrase_gaps":flagged,"all_automatic_gates_passed":ready,"human_approval_required":True,"takes":results}
    (args.root/"release-validation.json").write_text(json.dumps(report,indent=2))
    rows=["# Creator-01 validation","",f"Automated checks: {passed}/{args.expected}; natural EOS: {eos}/{args.expected}; within-phrase gap flags: {flagged}.","", "No timing edits. Whisper word boundaries are approximate; phrase-gap flags require listening, not automatic waveform modification.","","| Take | Duration | WER | Max quiet | Within-phrase flags | Gate |","|---|---:|---:|---:|---:|---|"]
    for r in results:
        if "error" in r:
            rows.append(f"| {r['name']} | — | — | — | — | ERROR |")
        else:
            rows.append(f"| {r['name']} | {r['duration_seconds']:.2f}s | {100*r['wer']:.1f}% | {r['longest_internal_quiet_seconds']:.2f}s | {len(r['flagged_within_phrase'])} | {'PASS' if r['automatic_pass'] else 'FAIL'} |")
    rows+=["", "Manual listening and voice identity approval are mandatory before production promotion."]
    (args.root/"release-report.md").write_text("\n".join(rows)+"\n")
    print("\n".join(rows))
    if not ready: raise SystemExit("Incomplete or failing validation matrix")
if __name__=="__main__": main()
