"""Download only shards required by pinned upstream Drama3MmprojModel.filter_tensors."""
import sys,json,shutil,hashlib
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from safetensors import safe_open

out,diag=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True);diag.mkdir(parents=True,exist_ok=True)
repo="fishaudio/drama-3";rev="78e5ab79e49aa9a25abe8799eff2c4d73a1c3216"
info=HfApi().model_info(repo,revision=rev,files_metadata=True)
assert info.sha==rev
files={f.rfilename:f for f in info.siblings}
def download(name):
    path=Path(hf_hub_download(repo,name,revision=rev,local_dir=out))
    assert path.stat().st_size==files[name].size
    sha=getattr(files[name].lfs,"sha256",None)
    if sha:
        with path.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    return path
idx="model.safetensors.index.json"
index=json.loads(download(idx).read_text())
weights=index["weight_map"]
required={k:v for k,v in weights.items() if k.startswith("audio_decoder") or k=="model.language_model.embed_tokens.weight"}
assert required and "model.language_model.embed_tokens.weight" in required
assert any(k.startswith("audio_decoder_mtp.heads.") for k in required)
shards=sorted(set(required.values()))
metadata=[n for n in files if "/" not in n and n.endswith(".json") and n!=idx]
selected=sorted(set(shards+metadata+["codec.pth"]))
needed=sum(files[n].size for n in selected)
assert shutil.disk_usage(out).free>needed+7*1024**3,("Insufficient disk to convert projector",needed)
for n in selected:download(n)
# Upstream validates all tensor names in loaded shards. Rebuild index to describe
# exactly those complete shards, never silently skip a required audio tensor.
actual={}
for shard in shards:
    with safe_open(str(out/shard),framework="pt",device="cpu") as f:
        for k in f.keys():
            assert weights.get(k)==shard,k
            actual[k]=shard
assert all(actual.get(k)==v for k,v in required.items())
index["weight_map"]=actual
(out/idx).write_text(json.dumps(index))
(diag/"projector-source.json").write_text(json.dumps({"repo":repo,"checkpoint_revision":rev,"required_tensor_count":len(required),"selected_shards":shards,"files":selected,"bytes":needed},indent=2))
print("Required audio tensors:",len(required),"downloaded shards:",shards)
