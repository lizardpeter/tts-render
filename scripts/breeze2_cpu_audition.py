"""Research-only Breeze TTS 2 CPU audition using upstream direct generation."""
import argparse,json,sys,time,hashlib,resource
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--text",required=True)
    p.add_argument("--instruction",required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.upstream.resolve()))
    from breeze_infer.runtime import load_runtime,set_all_seeds,update_generation_config_for_breeze
    from breeze_infer.templates import prepare_inputs,get_template,select_template_name
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available(),"CPU-only audition"
    start=time.perf_counter()
    tokenizer,model,codec=load_runtime(a.checkpoint,device="cpu",attn_implementation="eager")
    update_generation_config_for_breeze(model)
    print("Model loaded",time.perf_counter()-start,"dtype",next(model.parameters()).dtype,flush=True)
    assert next(model.parameters()).dtype==torch.bfloat16
    request={"id":"research","text":a.text,"speaker":"S0","instruction":a.instruction}
    set_all_seeds(a.seed)
    with torch.inference_mode():
        inputs=prepare_inputs(tokenizer,codec,model,[request],get_template(select_template_name(request)),guidance_scale=4.0,guidance_scale_ref=None,guidance_scale_ins=None)
        set_all_seeds(a.seed)
        # Direct generation is the upstream documented API, not the CUDA streaming wrapper.
        # Return EOS rows for verification; no waveform edits or silence removal.
        t=time.perf_counter()
        result=model.generate(**inputs,output_audio=True,audio_tokenizer=codec,repetition_penalty=1.1,max_new_tokens=400,return_dict_in_generate=True)
        seconds=time.perf_counter()-t
    codes=result.sequences
    codes=codes.reshape(codes.shape[0],-1,model.config.num_codebooks)
    pad=(codes[0]==model.config.codebook_pad_token_id).all(dim=-1).nonzero()
    natural=bool(pad.numel())
    wav=result.audio[0]
    if isinstance(wav,torch.Tensor):wav=wav.detach().float().cpu().numpy()
    wav=np.asarray(wav).squeeze()
    assert wav.ndim==1 and wav.size>0 and np.isfinite(wav).all()
    sr=int(model.config.codec_config.sampling_rate)
    sf.write(a.out/"breeze.wav",wav,sr,subtype="FLOAT")
    (a.out/"script.txt").write_text(a.text+"\n")
    (a.out/"generation.json").write_text(json.dumps({"seed":a.seed,"instruction":a.instruction,"device":"cpu","backbone_dtype":str(next(model.parameters()).dtype),"cfg_scale":4.0,"sampling":"upstream defaults","natural_eos_pad_frame":natural,"generated_rows":int(codes.shape[1]),"seconds":len(wav)/sr,"inference_seconds":seconds,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"sha256":hashlib.sha256((a.out/"breeze.wav").read_bytes()).hexdigest(),"research_only":True},indent=2))
    print((a.out/"generation.json").read_text(),flush=True)
    if not natural:raise SystemExit("No EOS pad frame; audition may be incomplete")
if __name__=="__main__":main()
