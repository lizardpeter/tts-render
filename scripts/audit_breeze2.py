"""Audit unchanged Breeze WAV, using independent ASR and energy measurements."""
import json,sys,math
from pathlib import Path
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from audit_interword_timing import quiet_intervals
from validate_creator_release import tokens,edit
root=Path(sys.argv[1])
p=root/"breeze.wav"
x,sr=sf.read(p,dtype="float32",always_2d=True)
g=math.gcd(sr,16000)
model=WhisperModel("small.en",device="cpu",compute_type="int8",cpu_threads=4)
segs,_=model.transcribe(resample_poly(x.mean(axis=1),16000//g,sr//g),language="en",beam_size=5,condition_on_previous_text=False,word_timestamps=True)
segs=list(segs)
expected=(root/"script.txt").read_text().strip()
recognized=" ".join(s.text.strip() for s in segs)
q,threshold,duration=quiet_intervals(p)
internal=[float(b-a) for a,b in q if a>.005 and b<duration-.01]
generation=json.loads((root/"generation.json").read_text())
report={"expected":expected,"recognized":recognized,"wer":edit(tokens(expected),tokens(recognized))/max(1,len(tokens(expected))),"duration_seconds":duration,"max_internal_quiet_ms":round(1000*max(internal,default=0),1),"quiet_50_99":sum(.05<=v<.1 for v in internal),"quiet_100_249":sum(.1<=v<.25 for v in internal),"quiet_250_plus":sum(v>=.25 for v in internal),"generation":generation,"listening_approval":False,"research_only":True}
(root/"audit.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
if report["wer"]>.05 or not generation["natural_eos_pad_frame"] or report["max_internal_quiet_ms"]>750:raise SystemExit("Research audition failed automatic quality criteria")
