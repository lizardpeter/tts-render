"""Independent ASR, not forced alignment, before declaring an audition usable."""
import json,re,sys,math
from pathlib import Path
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
import soundfile as sf
import numpy as np
def words(t):
    t=t.lower().replace("’","'").replace("'","")
    t=re.sub(r"\bm\s*w\s*(?:three|3)\b","mw3",t)
    t=re.sub(r"\bmodern warfare three\b","modern warfare 3",t)
    t=re.sub(r"\b(?:number )?5\b",lambda m:m[0].replace("5","five"),t)
    return re.findall(r"[a-z0-9]+",t)
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
root=Path(sys.argv[1])
model=WhisperModel("small.en",device="cpu",compute_type="int8",cpu_threads=4)
results=[]
for d in sorted(root.glob("creator-01-conditioned-*")):
    p=d/"raw/mw3.wav"
    if not p.exists(): continue
    x,sr=sf.read(p,dtype="float32",always_2d=True)
    g=math.gcd(sr,16000)
    audio=resample_poly(x.mean(axis=1),16000//g,sr//g).astype(np.float32)
    seg,_=model.transcribe(audio,language="en",beam_size=5,condition_on_previous_text=False)
    seg=list(seg)
    actual=" ".join(s.text.strip() for s in seg)
    expected=(d/"scripts.txt").read_text().strip()
    a,b=words(expected),words(actual)
    wer=distance(a,b)/max(1,len(a))
    gate_path=d/"diagnostics/quality-gate.json"
    gate=json.loads(gate_path.read_text()) if gate_path.exists() else {"passed":False}
    result={"name":d.name,"expected":expected,"recognized":actual,"wer":wer,"signal_gate_passed":gate["passed"],"asr_passed":wer<=.05 and bool(seg) and all(s.avg_logprob>=-1.0 and s.no_speech_prob<=.6 for s in seg),"human_listening_verified":False}
    result["candidate_passed"]=result["signal_gate_passed"] and result["asr_passed"]
    (d/"diagnostics/asr-verification.json").write_text(json.dumps(result,indent=2))
    results.append(result)
root.mkdir(exist_ok=True)
(root/"verification.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
# Archive failures too; never advertise a candidate as approved.
if not any(r["candidate_passed"] for r in results): raise SystemExit("No candidate passed both audio and transcript gates")
