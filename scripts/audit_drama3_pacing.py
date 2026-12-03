"""Inspect actual waveform gaps and runtime frame accounting; no audio edits."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

root = Path(sys.argv[1])
diag = root / "diagnostics"
log = (diag / "mw3-file-mapped.log").read_text(errors="replace")
chunks = []
windows = []
for line in log.splitlines():
    if "PACING_CHUNK_BEGIN" in line:
        m = re.search(r"index=(\d+) sample=(\d+) bytes=(\d+) rows=(\d+)", line)
        i, start, size, rows = map(int, m.groups())
        chunks.append(dict(index=i,start_sample=start,text_bytes=size,prompt_rows=rows))
    elif "PACING_WINDOW" in line:
        m = re.search(r"first=(\d+) frames=(\d+) samples=(\d+) expected=(\d+)", line)
        first, frames, samples, expected = map(int,m.groups())
        windows.append(dict(chunk=chunks[-1]["index"], first_frame=first, frames=frames,samples=samples,expected=expected))
    elif "PACING_CHUNK_END" in line:
        m = re.search(r"index=(\d+) frames=(\d+) ended=(\d+) stopped=(\d+)",line)
        i, frames, ended, stopped = map(int,m.groups())
        chunks[-1].update(frames=frames,ended=bool(ended),stopped=bool(stopped))

def inspect(path):
    x,sr = sf.read(path,always_2d=True)
    n=len(x)
    hop=max(1,round(sr*.01))
    count=n//hop
    if not count: raise ValueError("empty audio")
    rms=np.sqrt(np.mean(x[:count*hop].reshape(count,hop,-1)**2,axis=(1,2)))
    db=20*np.log10(np.maximum(rms,1e-10))
    # A quiet-run threshold relative to each recording's own active speech,
    # and no louder than -35 dBFS. Not a speech recognizer.
    threshold=min(-35.,float(np.percentile(db,90))-28.)
    mask=db<=threshold
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    gaps=[]
    short_gaps=[]
    for a,b in zip(edges[::2],edges[1::2]):
        if (b-a)*hop/sr < .08: continue
        kind="leading" if a==0 else "trailing" if b==count else "internal"
        entry=dict(start_seconds=a*hop/sr,end_seconds=b*hop/sr,seconds=(b-a)*hop/sr,kind=kind)
        if entry['seconds'] < .25:
            short_gaps.append(entry)
        else:
            gaps.append(entry)
    return dict(sample_rate=sr,samples=n,seconds=n/sr,quiet_threshold_dbfs=threshold,gaps=gaps,short_quiet_intervals=short_gaps,short_internal_count=sum(g['kind']=='internal' for g in short_gaps),
                longest_internal_quiet_seconds=max((g["seconds"] for g in gaps if g["kind"]=="internal"),default=0.))

audio={"raw":inspect(root/"raw/mw3.wav")}
if (root/"mastered/mw3.wav").exists():
    audio["mastered"]=inspect(root/"mastered/mw3.wav")
for chunk in chunks:
    chunk["start_seconds"]=chunk["start_sample"]/audio["raw"]["sample_rate"]
    for gap in audio["raw"]["gaps"]:
        if gap["start_seconds"]-.10<=chunk["start_seconds"]<=gap["end_seconds"]+.10:
            gap.setdefault("near_text_chunk_boundaries",[]).append(chunk["index"])
total=sum(w["samples"] for w in windows)
matches=bool(windows) and total==audio["raw"]["samples"] and all(w["samples"]==w["expected"] for w in windows)
result=dict(chunks=chunks,windows=windows,termination="forced_limit" if "reached --max-seconds" in log else "natural" if chunks and all(c.get("ended") and not c.get("stopped") for c in chunks) else "unverified",sample_count_matches=matches,emitted_samples=total,audio=audio,warning="10 ms energy gaps are candidates for review; short quiet intervals may be normal consonant closures or breaths, not necessarily defects. No pauses removed.")
(diag/"pacing.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
if not matches: raise SystemExit("Runtime sample accounting mismatch")
