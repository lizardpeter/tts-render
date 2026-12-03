"""Compare exact code traces and reference hashes; no requirement that native equals portable."""
import sys,re,json,hashlib
from pathlib import Path
root=Path(sys.argv[1]); root.mkdir(exist_ok=True)
portable_only="--portable-only" in sys.argv[2:]
takes={}
for d in sorted(root.glob("creator-01-conditioned-deterministic-*")):
    name=d.name.split("deterministic-",1)[1].rsplit("-",1)[0]
    try:
        log=(d/"diagnostics/mw3-file-mapped.log").read_text(errors="replace")
        prompt=re.findall(r"PROMPT_TRACE rows=\d+ width=\d+ hash=([0-9a-f]+)",log)
        codes=re.findall(r"CODE_TRACE frame=(\d+) main=(-?\d+) codes=([0-9,]+)",log)
        eos=re.findall(r"EOS_TRACE frame=(\d+) selected=(-?\d+) eos=(-?\d+) rank=(\d+) gap=([0-9.]+)",log)
        assert len(prompt)==1 and codes and eos,"missing traces"
        assert all(int(c[0])==i for i,c in enumerate(codes))
        takes[name]={"prompt_hash":prompt[0],"codes":codes,"eos":eos,"voice_sha256":hashlib.sha256((d/"reference/creator-01.voice.gguf").read_bytes()).hexdigest(),"raw_sha256":hashlib.sha256((d/"raw/mw3.wav").read_bytes()).hexdigest(),"cpu_options":(d/"diagnostics/cpu-build-options.txt").read_text(),"cpu_model":next((l.strip() for l in (d/"diagnostics/cpu.txt").read_text().splitlines() if l.startswith("Model name:")),"unknown")}
    except Exception as exc: takes[name]={"error":repr(exc)}
def diff(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b)) if len(a)!=len(b) else None
pairs=[]
for script in ("mw3","gaming"):
    targets=[(script+"-portable-a",script+"-portable-b")]
    if not portable_only: targets.append((script+"-portable-a",script+"-native"))
    for a,b in targets:
        x,y=takes.get(a,{}),takes.get(b,{})
        if "codes" not in x or "codes" not in y:
            pairs.append({"a":a,"b":b,"status":"missing or invalid"});continue
        pairs.append({"a":a,"b":b,"same_voice":x["voice_sha256"]==y["voice_sha256"],"same_prompt":x["prompt_hash"]==y["prompt_hash"],"first_code_difference":diff(x["codes"],y["codes"]),"first_eos_logit_trace_difference":diff(x["eos"],y["eos"]),"identical_pcm_file":x["raw_sha256"]==y["raw_sha256"],"cpu_a":x["cpu_model"],"cpu_b":y["cpu_model"]})
report={"comparisons":pairs,"takes":{n:{k:v for k,v in t.items() if k not in ("codes","eos")} for n,t in takes.items()},"note":"FNV prompt hash is diagnostic; exact code rows and SHA256 voice/WAV hashes are independently compared. Fixed ISA does not guarantee cross-CPU floating point equality."}
(root/"reproducibility.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
if len(takes)!=(4 if portable_only else 6) or any("codes" not in t for t in takes.values()):raise SystemExit("Incomplete trace matrix")
if len({t["voice_sha256"] for t in takes.values()})!=1:raise SystemExit("Reference was not identical")
if any(p.get("same_prompt") is not True for p in pairs):raise SystemExit("Prompt mismatch")
portable=[p for p in pairs if p["b"].endswith("-portable-b")]
if any(p["first_code_difference"] is not None or not p["identical_pcm_file"] for p in portable):raise SystemExit("Portable ISA has not achieved bit-exact repeatability")
