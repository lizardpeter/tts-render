"""Non-destructive quiet-gap preview. Never certifies an incomplete generation."""
import argparse, json
from pathlib import Path
import numpy as np
import soundfile as sf

def tighten(x, sr, threshold=-49.9, min_gap=.25, keep=.22, tail_min=.5):
    if x.ndim not in (1,2) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono/stereo waveform")
    h=max(1,round(sr*.01))
    n=len(x)//h
    if not n: return x.copy(), []
    windows=x[:n*h].reshape(n,h,-1)
    db=20*np.log10(np.maximum(1e-10,np.sqrt(np.mean(windows**2,axis=(1,2)))))
    edges=np.flatnonzero(np.diff(np.r_[False,db<threshold,False].astype(int)))
    cuts=[]
    for a,b in zip(edges[::2],edges[1::2]):
        if b==n and (b-a)*h/sr>=tail_min:
            l=min(len(x),a*h+round(keep*sr))
            # Require the actual final partial window to be quiet as well.
            rem=x[n*h:]
            if rem.size and np.max(np.abs(rem))>10**(threshold/20): continue
            if l<len(x): cuts.append((l,len(x),"trailing"))
        elif a>0 and b<n and (b-a)*h/sr>=min_gap:
            k=round(keep*sr)
            l=a*h+k//2; r=b*h-(k-k//2)
            if r>l: cuts.append((l,r,"internal"))
    y=x.copy(); parts=[]; start=0; fade=round(.005*sr)
    for l,r,kind in cuts:
        p=y[start:l].copy()
        if fade and len(p)>=fade:
            p[-fade:]*=np.linspace(1,0,fade).reshape((-1,)+(1,)*(x.ndim-1))
        parts.append(p)
        if fade and r+fade<=len(y):
            y[r:r+fade]*=np.linspace(0,1,fade).reshape((-1,)+(1,)*(x.ndim-1))
        start=r
    parts.append(y[start:])
    return np.concatenate(parts), cuts

def main():
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--threshold-dbfs",type=float,default=-49.9)
    p.add_argument("--min-gap",type=float,default=.25)
    p.add_argument("--keep-gap",type=float,default=.22)
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve(): p.error("Never overwrite the original")
    if not -100<=args.threshold_dbfs<=-35 or not .1<=args.keep_gap<args.min_gap: p.error("Unsafe gap parameters")
    x,sr=sf.read(args.input)
    y,cuts=tighten(x,sr,args.threshold_dbfs,args.min_gap,args.keep_gap)
    sf.write(args.output,y,sr,subtype="PCM_24")
    report={"sample_rate":sr,"source_samples":len(x),"preview_samples":len(y),"cuts":[{"start_sample":int(l),"end_sample":int(r),"kind":k} for l,r,k in cuts],"production_approved":False,"warning":"Quiet-gap preview only. Does not establish correct transcript or natural termination. Remap timestamps from the original sample intervals."}
    args.output.with_suffix(".edits.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
