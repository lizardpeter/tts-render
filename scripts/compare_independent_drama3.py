"""Independent runtime comparison; never invent EOS or frame-accounting evidence."""
import json,sys,math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from audit_interword_timing import quiet_intervals
from validate_creator_release import tokens,edit

root=Path(sys.argv[1])
expected=(root/"script.txt").read_text().strip()
model=WhisperModel("small.en",device="cpu",compute_type="int8",cpu_threads=4)
rows=[]
for name in ("speech-cpp-baseline","llama-cpp"):
    path=root/"raw"/(name+".wav")
    audio,sr=sf.read(path,always_2d=True,dtype="float32")
    assert len(audio) and np.isfinite(audio).all()
    g=math.gcd(sr,16000)
    seg,_=model.transcribe(resample_poly(audio.mean(axis=1),16000//g,sr//g),language="en",beam_size=5,condition_on_previous_text=False,word_timestamps=True)
    seg=list(seg); spoken=" ".join(s.text.strip() for s in seg)
    q,threshold,duration=quiet_intervals(path)
    internal=[float(b-a) for a,b in q if a>.005 and b<duration-.01]
    rows.append({"runtime":name,"expected":expected,"recognized":spoken,"wer":edit(tokens(expected),tokens(spoken))/max(1,len(tokens(expected))),"duration_seconds":duration,
                 "max_internal_quiet_ms":round(1000*max(internal,default=0),1),"internal_quiet_50_99":sum(.05<=v<.1 for v in internal),
                 "internal_quiet_100_249":sum(.1<=v<.25 for v in internal),"internal_quiet_250_plus":sum(v>=.25 for v in internal),
                 "sample_rate":sr,"asr_words":[{"word":w.word,"start":float(w.start),"end":float(w.end)} for s in seg for w in (s.words or [])]})
result={"takes":rows,"limitations":"Independent ASR and raw waveform only. EOS/frame accounting is not assumed. Different GGUF conversion, codec precision and sampler may change outputs; not an isolated variable experiment or proof of runtime defect. Listening required."}
(root/"comparison.json").write_text(json.dumps(result,indent=2))
report=["# Independent Drama 3 comparison","","| Runtime | Duration | WER | Max internal quiet ms | 50–99 ms | 100–249 ms | 250+ ms |","|---|---:|---:|---:|---:|---:|---:|"]
for r in rows:report.append(f"| {r['runtime']} | {r['duration_seconds']:.2f} | {100*r['wer']:.1f}% | {r['max_internal_quiet_ms']} | {r['internal_quiet_50_99']} | {r['internal_quiet_100_249']} | {r['internal_quiet_250_plus']} |")
report+=["",result["limitations"]]
(root/"comparison.md").write_text("\n".join(report)+"\n");print("\n".join(report))
