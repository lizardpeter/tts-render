"""Derive a provisional reference from the approved original, never its runaway tail."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
src,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
meta=json.loads((src/"profile.json").read_text())
raw=src/"original-raw.wav"
assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta["audio"]["raw"]["sha256"]
x,sr=sf.read(raw)
end=456704
assert sr==44100 and len(x)>=end
sf.write(out/"reference.wav",x[:end],sr,subtype="PCM_16")
model=WhisperModel("small.en",device="cpu",compute_type="int8",cpu_threads=4)
audio=resample_poly(x[:end].astype(np.float32),160,441).astype(np.float32)
if audio.ndim==2: audio=audio.mean(axis=1)
segments,info=model.transcribe(audio,language="en",beam_size=5,condition_on_previous_text=False,word_timestamps=True)
segments=list(segments)
text=" ".join(s.text.strip() for s in segments).strip()
if not text or len(text.split())<5 or any(s.avg_logprob < -1.0 or s.no_speech_prob > .6 for s in segments):
    raise RuntimeError("Independent transcription too uncertain for candidate reference")
(out/"transcript.txt").write_text(text+"\n")
record={"source_sha256":meta["audio"]["raw"]["sha256"],"source_start_sample":0,"source_end_sample":end,"sample_rate":sr,"transcript":text,"recognizer":"faster-whisper small.en int8","human_verified":False,"segments":[{"start":s.start,"end":s.end,"text":s.text,"avg_logprob":s.avg_logprob,"no_speech_prob":s.no_speech_prob} for s in segments]}
(out/"reference.json").write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
