"""Prepare two candidate references without editing speech or assuming the requested transcript."""
import hashlib,json,math,re,sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

root=Path(sys.argv[1]); out=Path(sys.argv[2])
model=WhisperModel("small.en",device="cpu",compute_type="int8",cpu_threads=4)
def recognize(x,sr):
    g=math.gcd(sr,16000)
    y=resample_poly(x.mean(axis=1),16000//g,sr//g).astype(np.float32)
    seg,_=model.transcribe(y,language="en",beam_size=5,condition_on_previous_text=False,word_timestamps=True)
    seg=list(seg)
    assert seg and all(s.avg_logprob>=-1 and s.no_speech_prob<=.6 for s in seg),"uncertain reference transcript"
    return " ".join(s.text.strip() for s in seg), [w for s in seg for w in (s.words or [])]
def norm(t): return re.findall(r"[a-z0-9]+",t.lower().replace("’","").replace("'",""))
def save(name,x,sr,start,end,expected,source,provenance):
    assert 0<=start<end<=len(x) and (end-start)/sr>=2
    wav=x[start:end]
    text,words=recognize(wav,sr)
    assert norm(text)==norm(expected),f"Reference mismatch: {text!r} != {expected!r}"
    assert all(w.probability>=.4 for w in words),"low confidence word"
    p=out/name;p.mkdir(parents=True,exist_ok=True)
    sf.write(p/"reference.wav",wav,sr,subtype="PCM_16")
    (p/"transcript.txt").write_text(text+"\n")
    record={"reference_id":name,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"source_start_sample":start,"source_end_sample":end,"sample_rate":sr,"transcript":text,"provenance":provenance,"human_verified":False,"note":"Contiguous excerpt only. No gap compression or pitch change. Synthetic derivative is not approved as a replacement voice."}
    (p/"reference.json").write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))

# Original user-selected waveform: select only the opening question using ASR word boundaries.
src=root/"original"/"reference.wav"
x,sr=sf.read(src,dtype="float32",always_2d=True)
text,words=recognize(x,sr)
idx=next(i for i,w in enumerate(words) if w.word.strip().lower().rstrip("?!.,")=="maps")
assert idx>=5 and idx+1<len(words),"opening question boundary unavailable"
end=min(len(x),round(sr*min(words[idx].end+.12,(words[idx].end+words[idx+1].start)/2)))
expected="".join(w.word for w in words[:idx+1]).strip()
save("original-opening",x,sr,0,end,expected,src,"original first chunk, independently transcribed question")

# Different text from the same conditioned voice; confirm every word before reusing.
d=root/"unseen"
assert json.loads((d/"diagnostics/quality-gate.json").read_text())["passed"]
src=d/"raw/mw3.wav"
x,sr=sf.read(src,dtype="float32",always_2d=True)
expected=(d/"scripts.txt").read_text().strip()
save("nonoverlapping-generated",x,sr,0,len(x),expected,src,"Q8 seed 124 conditioned candidate, run 47020270483, artifact 15679961441; identity not yet listening-approved")
