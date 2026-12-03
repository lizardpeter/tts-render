"""First-frame tensor fingerprints, with exact IEEE bit patterns at selected indices.
Does not change the RNG or sampling algorithm.
"""
from pathlib import Path
import sys
p=Path(sys.argv[1])/"src/families/drama3/synthesizer.cpp"
s=p.read_text()
def replace(old,new):
    global s
    if s.count(old)!=1:raise RuntimeError("Upstream mismatch: "+old)
    s=s.replace(old,new,1)
replace("#include <algorithm>","#include <algorithm>\n#include <cstdint>\n#include <cmath>\n#include <cstdio>\n#include <cstring>\n#include <cstdlib>")
replace("namespace {\n",'''namespace {

bool trace_tensors() {
    const char *flag = std::getenv("SPEECH_DRAMA3_TRACE_TENSORS");
    return flag && std::strcmp(flag, "1") == 0;
}

void tensor_trace(const char *stage, int index, const std::vector<float> &values) {
    if (!trace_tensors()) return;
    uint64_t hash = UINT64_C(14695981039346656037);
    double sum = 0, square = 0;
    size_t nonfinite = 0;
    for (float value : values) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 255u;
            hash *= UINT64_C(1099511628211);
        }
        if (std::isfinite(value)) {
            sum += (double)value;
            square += (double)value * value;
        } else ++nonfinite;
    }
    std::fprintf(stderr, "TENSOR_TRACE stage=%s index=%d count=%zu hash=%016llx nonfinite=%zu sum=%a square=%a samples=",
        stage, index, values.size(), (unsigned long long)hash, nonfinite, sum, square);
    const size_t samples = std::min<size_t>(16, values.size());
    for (size_t i = 0; i < samples; ++i) {
        const size_t j = samples > 1 ? i*(values.size()-1)/(samples-1) : 0;
        uint32_t bits;
        std::memcpy(&bits, &values[j], sizeof(bits));
        std::fprintf(stderr, "%08x,", (unsigned)bits);
    }
    std::fprintf(stderr, "\\n");
}
''')
# Split the nested calls without altering evaluation or tensor computations.
replace("    const std::vector<float> hidden = text_.run(text_.embed(rows_of_head, head), head);",
'''    const std::vector<float> head_embedding = text_.embed(rows_of_head, head);
    tensor_trace("head_embedding", 0, head_embedding);
    const std::vector<float> hidden = text_.run(head_embedding, head);
    tensor_trace("head_hidden", 0, hidden);''')
replace("    const std::vector<float> rest = text_.run(text_.embed(std::vector<int32_t>(rows.begin() + head * width, rows.end()), n - head), n - head);",
'''    const std::vector<float> rest_embedding = text_.embed(std::vector<int32_t>(rows.begin() + head * width, rows.end()), n - head);
    tensor_trace("rest_embedding", 0, rest_embedding);
    const std::vector<float> rest = text_.run(rest_embedding, n - head);
    tensor_trace("rest_hidden", 0, rest);''')
replace("        const auto main_logits = text_.logits(last);","""        if (step == 0) tensor_trace("first_hidden", 0, last);
        const auto main_logits = text_.logits(last);
        if (step == 0) tensor_trace("main_logits", 0, main_logits);""")
replace("        const std::vector<int32_t> codes = decoder_.step(last, frame, main, [&](int, const std::vector<float> & logits) {\n            return sampler.code(logits, uniform(rng));\n        });",
'''        const std::vector<int32_t> codes = decoder_.step(last, frame, main, [&](int book, const std::vector<float> & logits) {
            if (step == 0) tensor_trace("residual_logits", book, logits);
            return sampler.code(logits, uniform(rng));
        });''')
p.write_text(s)
