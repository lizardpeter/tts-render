"""Compile and execute the patched candidate-selection function without weights."""
import pathlib,subprocess,sys,tempfile
src=(pathlib.Path(sys.argv[1])/"src/families/drama3/sampler.cpp").read_text()
begin=src.index("Candidates candidates(")
end=src.index("\nFrameSampler::FrameSampler",begin)
fn=src[begin:end]
main=r'''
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
struct Sampling {float temperature=1;int top_k=4097;float top_p=.9f;};
struct Candidates {std::vector<int32_t> tokens;std::vector<double> weights;};
'''
main+=fn+r'''
int main(){
    Sampling s;
    s.top_p=.7f;
    std::vector<float> v={float(std::log(.6)),float(std::log(.25)),float(std::log(.15))};
    assert(candidates(v,s,false).tokens==std::vector<int32_t>{0});
    assert((candidates(v,s,true).tokens==std::vector<int32_t>{0,1}));
    s.top_k=1;assert(candidates(v,s,true).tokens.size()==1);
    s.top_k=4097;s.top_p=.1f;assert(candidates(v,s,true).tokens.size()==1);
    s.top_p=.9f;std::vector<float> flat(4097,0);
    assert(candidates(flat,s,true).tokens.size()==3688);
    assert(candidates(flat,s,false).tokens.size()==3687);
    s.top_k=30;assert(candidates(flat,s,true).tokens.size()==30);
    std::cout<<"7 candidate-selection checks passed\n";
}
'''
with tempfile.TemporaryDirectory() as d:
    p=pathlib.Path(d)/"test.cpp";p.write_text(main)
    binary=pathlib.Path(d)/"test"
    subprocess.run(["c++","-std=c++17","-O2",str(p),"-o",str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
