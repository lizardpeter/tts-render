"""Compare identical-code audio, including around streaming window seams."""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
root=Path(sys.argv[1])
diag=root/"diagnostics"
a=np.fromfile(diag/"codec-whole.f32",dtype="<f4")
b=np.fromfile(diag/"codec-streamed.f32",dtype="<f4")
report=json.loads((diag/"pacing.json").read_text())
sr=report["audio"]["raw"]["sample_rate"]
assert len(a)==len(b)==report["audio"]["raw"]["samples"]
assert np.isfinite(a).all() and np.isfinite(b).all()
def stats(x,y):
    diff=x.astype("float64")-y
    return {"rms_error":float(np.sqrt(np.mean(diff**2))),"peak_error":float(np.max(np.abs(diff))),"snr_db":float(10*np.log10((np.sum(x.astype("float64")**2)+1e-30)/(np.sum(diff**2)+1e-30)))}
seams=[]
offset=0
for w in report["windows"]:
    if w["first_frame"]>0:
        n=round(.08*sr)
        lo=max(0,offset-n); hi=min(len(a),offset+n)
        seams.append({"sample":offset,"seconds":offset/sr,**stats(a[lo:hi],b[lo:hi])})
    offset+=w["samples"]
result={"whole_vs_streamed":stats(a,b),"seams":seams,"samples":len(a),"sample_rate":sr,"note":"Identical codes; differences arise after token generation. Waveform equality does not establish natural prosody."}
sf.write(root/"raw/whole-decode.wav",a,sr,subtype="PCM_24")
sf.write(root/"raw/streamed-decode.wav",b,sr,subtype="PCM_24")
(diag/"codec-comparison.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
