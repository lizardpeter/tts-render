"""Opt-in SGLang semantic sampling and independent residual cap for pinned speech.cpp."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/"src/families/drama3"
def change(p,pairs):
    s=p.read_text()
    for old,new in pairs:
        if s.count(old)!=1: raise RuntimeError(f"Upstream mismatch in {p}: {old}")
        s=s.replace(old,new,1)
    p.write_text(s)
change(root/"sampler.h",[
    ("Candidates candidates(const std::vector<float> & logits, const Sampling & s);",
     "Candidates candidates(const std::vector<float> & logits, const Sampling & s, bool keep_crossing = false);"),
    ("    Sampling request_, repeat_;","    Sampling request_, repeat_, residual_;\n    bool semantic_inclusive_ = false;")
])
change(root/"sampler.cpp",[
    ("#include <algorithm>","#include <algorithm>\n#include <cstdlib>\n#include <cstring>\n#include <cstdio>\n#include <stdexcept>"),
    ("Candidates candidates(const std::vector<float> & logits, const Sampling & s) {","Candidates candidates(const std::vector<float> & logits, const Sampling & s, bool keep_crossing) {"),
    ("        cumulative += p / sum;\n        if (r > 0 && cumulative > s.top_p) break;",
     "        const double previous = cumulative;\n        cumulative += p / sum;\n        if (r > 0 && (keep_crossing ? previous > s.top_p : cumulative > s.top_p)) break;"),
    ('      token_ids_(m.i32_array("drama3.output.token_ids")) {}',
     '''      token_ids_(m.i32_array("drama3.output.token_ids")) {
    residual_ = request_;
    const char * mode = std::getenv("SPEECH_DRAMA3_SAMPLER");
    const bool sglang = mode && std::strcmp(mode, "sglang") == 0;
    semantic_inclusive_ = sglang || (mode && std::strcmp(mode, "semantic-inclusive") == 0);
    const bool cap = sglang || (mode && std::strcmp(mode, "residual-cap") == 0);
    if (cap) residual_.top_k = std::min(request_.top_k, 30);
    if (mode && std::strcmp(mode, "legacy") != 0 && !semantic_inclusive_ && !cap)
        throw std::invalid_argument("Unknown Drama 3 sampler mode");
    std::fprintf(stderr, "SAMPLER_POLICY mode=%s semantic_top_k=%d residual_top_k=%d semantic_inclusive=%d repeat_top_k=%d\\n",
        mode ? mode : "legacy", request_.top_k, residual_.top_k, (int)semantic_inclusive_, repeat_.top_k);
}'''),
    ("const Candidates drawn = candidates(logits, request_);","const Candidates drawn = candidates(logits, request_, semantic_inclusive_);"),
    ("const Candidates redrawn = candidates(logits, repeat_);","const Candidates redrawn = candidates(logits, repeat_, semantic_inclusive_);"),
    ("const Candidates c = candidates(logits, request_);","const Candidates c = candidates(logits, residual_);")
])
