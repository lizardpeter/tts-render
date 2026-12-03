"""Bounded regeneration and transparent quality gate. Never edit a waveform."""
import argparse,hashlib,json,re,shutil
from pathlib import Path

SEEDS=(124,42,927)
SCRIPTS=("mw3","gaming")
def termination(log,samples):
    rows=re.findall(r"RETRY_TELEMETRY stop=(\d+) frames=(\d+) limit=(\d+) samples=(\d+)",log)
    if len(rows)!=1:return False,"missing or ambiguous runtime telemetry"
    stop,frames,limit,reported=map(int,rows[0])
    if stop!=1 or not 0<frames<limit:return False,"natural stop not established"
    if reported!=samples or frames*2048!=samples:return False,"frame/sample mismatch"
    return True,"runtime stop flag and sample accounting verified"

def defects(r):
    issues=[]
    if not r.get("natural_stop"):issues.append("natural stop not established")
    if not r.get("asr_confident"):issues.append("uncertain transcript")
    if r.get("wer",1)!=0:issues.append("transcript mismatch")
    if not 1<=r.get("duration",0)<=25:issues.append("abnormal duration")
    # Gross defect threshold, not a claim that shorter pauses are unnatural.
    if r.get("max_internal_ms",0)>1250:issues.append("extended internal quiet")
    if r.get("leading_ms",0)>800:issues.append("extended leading quiet")
    if r.get("trailing_ms",0)>800:issues.append("extended trailing quiet")
    if not r.get("valid_signal"):issues.append("invalid or empty signal")
    return issues

def pick_first(takes):
    return next((r for seed in SEEDS for r in takes if r.get("seed")==seed and not r.get("issues") and r.get("eligible") is True),None)

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def audit(root,seed):
    import math
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from faster_whisper import WhisperModel
    from validate_creator_release import tokens,edit
    from audit_interword_timing import quiet_intervals
    model=WhisperModel("small.en",device="cpu",compute_type="int8",cpu_threads=4)
    for script in SCRIPTS:
        d=root/"takes"/script
        d.mkdir(parents=True,exist_ok=True)
        r={"seed":seed,"script":script,"eligible":False}
        try:
            if (d/"exit-code.txt").read_text().strip()!="0":raise ValueError("runtime failed")
            p=d/"raw.wav";x,sr=sf.read(p,always_2d=True,dtype="float32")
            if not len(x) or not np.isfinite(x).all() or sr!=44100:raise ValueError("invalid raw waveform")
            expected=(d/"script.txt").read_text().strip()
            g=math.gcd(sr,16000)
            segs,_=model.transcribe(resample_poly(x.mean(axis=1),16000//g,sr//g),language="en",beam_size=5,condition_on_previous_text=False,word_timestamps=True)
            segs=list(segs);recognized=" ".join(s.text.strip() for s in segs)
            q,_,duration=quiet_intervals(p)
            quiet=[(float(a),float(b)) for a,b in q]
            internal=[(b-a)*1000 for a,b in quiet if a>.005 and b<duration-.01]
            stop,reason=termination((d/"inference.log").read_text(errors="replace"),len(x))
            r.update(expected=expected,recognized=recognized,wer=edit(tokens(expected),tokens(recognized))/max(1,len(tokens(expected))),asr_confident=bool(segs) and all(s.avg_logprob>=-1 and s.no_speech_prob<=.6 for s in segs),natural_stop=stop,termination_evidence=reason,duration=duration,valid_signal=bool(np.max(np.abs(x))>0.001),max_internal_ms=max(internal,default=0),leading_ms=max(((b-a)*1000 for a,b in quiet if a<=.005),default=0),trailing_ms=max(((b-a)*1000 for a,b in quiet if b>=duration-.01),default=0),quiet_50_149=sum(50<=v<150 for v in internal),quiet_150_299=sum(150<=v<300 for v in internal),quiet_300_plus=sum(v>=300 for v in internal),sha256=sha(p))
            r["issues"]=defects(r);r["eligible"]=not r["issues"]
        except Exception as e:r["issues"]=[str(e)]
        (d/"retry-audit.json").write_text(json.dumps(r,indent=2))
        print(json.dumps(r),flush=True)

def select(root,out):
    out.mkdir(parents=True,exist_ok=True)
    takes={s:[] for s in SCRIPTS};identities={};problems=[]
    for seed in SEEDS:
        d=root/f"drama3-fixed-reference-{seed}"
        try:
            model=json.loads((d/"diagnostics/model.json").read_text())
            ref=json.loads((d/"diagnostics/reference-source.json").read_text())
            identities[seed]=(model["revision"],model["checkpoint_revision"],model["sha256"],ref["sha256"],(d/"diagnostics/llama-revision.txt").read_text().strip(),(d/"diagnostics/projector-sha256.txt").read_text().split()[0])
        except Exception as e:problems.append(f"seed {seed}: missing provenance ({e})")
        for script in SCRIPTS:
            p=d/"takes"/script
            try:
                r=json.loads((p/"retry-audit.json").read_text())
                if r["seed"]!=seed or r["script"]!=script:raise ValueError("take identity mismatch")
                if (p/"raw.wav").is_file():
                    if r.get("sha256")!=sha(p/"raw.wav"):raise ValueError("raw hash mismatch")
                    target=out/"all-takes"/script/f"seed-{seed}.wav";target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p/"raw.wav",target)
                elif r.get("eligible"):raise ValueError("eligible WAV missing")
            except Exception as e:r={"seed":seed,"script":script,"issues":[str(e)],"eligible":False}
            takes[script].append(r)
    # Do not accept cross-run differences in model/reference or runtime identity.
    # Projector byte hashes may differ from GGUF metadata; fail closed if they do.
    if len(identities)!=len(SEEDS) or len(set(identities.values()))!=1:problems.append("model, reference, runtime or projector provenance differs/incomplete")
    chosen={}
    lines=["# Fixed-reference regeneration","","| Script | Seed | WER | Longest internal quiet ms | Eligible |","|---|---:|---:|---:|---|"]
    for script,rows in takes.items():
        for r in rows:lines.append(f"| {script} | {r['seed']} | {r.get('wer','—')} | {r.get('max_internal_ms','—')} | {r.get('eligible',False)} |")
        scripts={r["expected"] for r in rows if "expected" in r}
        if len(scripts)!=1:problems.append(script+": inconsistent/missing expected script")
    for script,rows in takes.items():
        r=pick_first(rows) if not problems else None
        if r:
            chosen[script]=r["seed"]
            target=out/"selected"/f"{script}.wav";target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(out/"all-takes"/script/f"seed-{r['seed']}.wav",target)
    report={"takes":takes,"selected":chosen,"provenance":identities,"problems":problems,"human_listening_required":True,"note":"First eligible take in predetermined seed order; no preference for fewer normal short pauses, no waveform processing."}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    lines+=["",f"Selected: {chosen}. Provenance problems: {problems}.","All available verified raw takes retained. Listening and identity approval required; selection is not production approval."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    if len(chosen)!=len(SCRIPTS):raise SystemExit("No eligible complete selection")
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("audit");a.add_argument("root",type=Path);a.add_argument("seed",type=int)
    s=sub.add_parser("select");s.add_argument("root",type=Path);s.add_argument("out",type=Path)
    a=p.parse_args()
    if a.mode=="audit":audit(a.root,a.seed)
    else:select(a.root,a.out)
