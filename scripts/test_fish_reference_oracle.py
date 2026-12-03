"""Compare the actual patched C++ candidate distribution to pinned SGLang reference PyTorch.
No model weights required. Does not claim equal draws from Torch's different RNG algorithm.
"""
import importlib.util,sys,types,subprocess,tempfile,json
from pathlib import Path
import numpy as np
import torch
root=Path(sys.argv[1])
reference=Path(sys.argv[2])
out=Path(sys.argv[3])
out.mkdir(parents=True,exist_ok=True)
# Only the imported type alias and four constants are needed; the oracle function is unchanged.
prefix="sglang_omni.models.fishaudio_drama3"
for name in ("sglang_omni","sglang_omni.models",prefix):
    m=types.ModuleType(name);m.__path__=[];sys.modules[name]=m
m=types.ModuleType(prefix+".config");m.ReferenceSamplingFallback=str;sys.modules[m.__name__]=m
m=types.ModuleType(prefix+".sampling")
m.MINIMUM_TEMPERATURE=1e-5;m.RAS_TEMPERATURE=1.;m.RAS_TOP_K=30;m.RAS_TOP_P=.95
sys.modules[m.__name__]=m
spec=importlib.util.spec_from_file_location("pinned_reference",reference)
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
src=(root/"src/families/drama3/sampler.cpp").read_text()
fn=src[src.index("Candidates candidates("):src.index("\nFrameSampler::FrameSampler")]
uniform_src=(root/"src/common/sampling.cpp").read_text()
uniform_fn=uniform_src[uniform_src.index("double uniform("):uniform_src.index("\nint pick(")]
synth=(root/"src/families/drama3/synthesizer.cpp").read_text()
start=synth.index("        const double redraw_uniform = uniform(rng);")
end=synth.index("        const int32_t main = sampler.main(",start)
draws=synth[start:end]
header=r'''
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <random>
constexpr float kMinTemperature = 1e-5f;
enum class Fault { Device };
struct Error : std::runtime_error { Error(Fault,const char *s):std::runtime_error(s){} };
std::runtime_error temperature_overflow(float){return std::runtime_error("temperature overflow");}
struct Sampling {float temperature=1;int top_k=4097;float top_p=1;};
struct Candidates {std::vector<int32_t> tokens;std::vector<double> weights;};
'''
main=r'''
int main(int argc,char**argv){
    if(argc>1){
        std::mt19937_64 rng(124);
        for(int i=0;i<16;i++){
''' +draws+r'''
            std::cout<<std::hexfloat<<first_uniform<<" "<<redraw_uniform<<" "<<uniform(rng)<<"\n";
        }
        return 0;
    }
    int n,legal;double eps;Sampling s;
    std::cout<<std::setprecision(17);
    while(std::cin>>n>>s.temperature>>s.top_k>>s.top_p>>eps>>legal){
        std::vector<float> v(n);
        for(float &x:v)std::cin>>x;
        auto c=candidates(v,s,false,eps,legal);
        double sum=std::accumulate(c.weights.begin(),c.weights.end(),0.);
        std::cout<<c.tokens.size();
        for(size_t i=0;i<c.tokens.size();i++)std::cout<<" "<<c.tokens[i]<<" "<<c.weights[i]/sum;
        std::cout<<"\n";
    }
}
'''
rng=np.random.default_rng(124)
cases=[]
for size,legal,eps in [(4097,0,.001),(4096,1024,0)]:
    for scale in [.1,1,3,8,20]:
        for k,p in [(4097,1.),(30,.9),(30,.95),(1,.1)]:
            for t in [.5,1.,1.5]:
                cases.append((rng.normal(0,scale,size).astype(np.float32),t,k,p,eps,legal))
    for v in [np.zeros(size,dtype=np.float32),np.arange(size,dtype=np.float32)%7,np.linspace(-15,0,size,dtype=np.float32)]:
        for k,p in [(4097,1.),(30,.9),(1,.1)]:
            cases.append((v,1.,k,p,eps,legal))
payload="\n".join(" ".join(map(str,[len(v),t,k,p,eps,legal,*v.tolist()])) for v,t,k,p,eps,legal in cases)+"\n"
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"test.cpp";p.write_text(header+fn+uniform_fn+main)
    binaries=[]
    for compiler in ["g++","clang++"]:
        b=Path(d)/compiler
        subprocess.run([compiler,"-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",str(p),"-o",str(b)],check=True)
        binaries.append(b)
    raw=[subprocess.check_output([str(b)],input=payload,text=True).splitlines() for b in binaries]
    traces=[subprocess.check_output([str(b),"rng"],text=True) for b in binaries]
    assert traces[0]==traces[1],"Explicit RNG assignments differ across compilers"
    assert raw[0]==raw[1],"Candidate outputs differ across compilers"
    assert len(raw[0])==len(cases)
    (out/"rng-trace.txt").write_text(traces[0])
    results=[]
    for i,((v,t,k,p,eps,legal),line) in enumerate(zip(cases,raw[0])):
        fields=line.split();ids=np.array(fields[1::2],dtype=np.int32)
        weights=np.array(fields[2::2],dtype=np.float64)
        assert int(fields[0])==len(ids)==len(weights)
        actual=np.zeros(len(v));actual[ids]=weights
        l,c,m=ref.truncate_candidates(torch.from_numpy(v)[None],t,k,p,eps,legal or None)
        expected=torch.zeros_like(l)
        expected.scatter_(1,c,torch.softmax(l.masked_fill(~m,float("-inf")),dim=-1))
        expected=expected[0].numpy().astype(np.float64)
        maxerr=float(np.max(np.abs(actual-expected)))
        tv=float(np.abs(actual-expected).sum()/2)
        mask_diff=int(np.count_nonzero((actual>0)!=(expected>0)))
        results.append(dict(case=i,size=len(v),temperature=t,top_k=k,top_p=p,epsilon=eps,legal=legal,max_error=maxerr,total_variation=tv,support_difference=mask_diff,passed=tv<=1e-5))
    report=dict(cases=len(results),passed=sum(r["passed"] for r in results),max_total_variation=max(r["total_variation"] for r in results),rng_compiler_equal=True,candidate_compiler_equal=True,results=results)
    (out/"oracle-report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2))
    for r in results:
        if not r["passed"]: print("MISMATCH",json.dumps(r))
    if report["passed"]!=report["cases"]:raise SystemExit("Reference probability mismatch")
