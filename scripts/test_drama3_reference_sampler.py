"""Execute patched reference candidate selection in a small compiled harness."""
from pathlib import Path
import subprocess,sys,tempfile
src=(Path(sys.argv[1])/"src/families/drama3/sampler.cpp").read_text()
fn=src[src.index("Candidates candidates("):src.index("\nFrameSampler::FrameSampler")]
header=r'''
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <cassert>
#include <iostream>
constexpr float kMinTemperature = 1e-5f;
enum class Fault { Device };
struct Error : std::runtime_error { Error(Fault, const char *s):std::runtime_error(s){} };
std::runtime_error temperature_overflow(float){return std::runtime_error("temperature overflow");}
struct Sampling {float temperature=1;int top_k=4097;float top_p=1;};
struct Candidates {std::vector<int32_t> tokens;std::vector<double> weights;};
'''
main=r'''
int main(){
    Sampling s;
    std::vector<float> v={0,-1,-10};
    assert((candidates(v,s,false,.001,0).tokens==std::vector<int32_t>{0,1}));
    assert(candidates(v,s,false,0,0).tokens.size()==3);
    assert(candidates(v,s,false,.99,0).tokens.size()==1);
    std::vector<float> illegal={-4,-3,0,1};
    assert((candidates(illegal,s,false,0,2).tokens==std::vector<int32_t>{1,0}));
    s.top_k=1;
    assert((candidates(illegal,s,false,0,2).tokens==std::vector<int32_t>{1}));
    s.top_k=4097;s.top_p=.01f;
    assert((candidates(illegal,s,false,0,2).tokens==std::vector<int32_t>{1}));
    s.top_p=1;
    std::vector<float> flat(4097,0);
    assert(candidates(flat,s,false,.001,0).tokens.size()==1);
    assert(candidates(flat,s,false,0,1024).tokens.size()==1024);
    std::cout<<"8 reference selection checks passed\n";
}
'''
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"test.cpp";p.write_text(header+fn+main)
    b=Path(d)/"test";subprocess.run(["c++","-std=c++17","-O2",str(p),"-o",str(b)],check=True);subprocess.run([str(b)],check=True)
