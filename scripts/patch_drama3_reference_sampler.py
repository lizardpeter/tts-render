"""Opt-in Fish reference sampler, following SGLang's reference_sampling.py."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/"src/families/drama3"
def change(path,pairs):
    s=path.read_text()
    for old,new in pairs:
        if s.count(old)!=1: raise RuntimeError(f"Upstream mismatch {path}: {old!r}")
        s=s.replace(old,new,1)
    path.write_text(s)
change(root/"sampler.h",[
    ("bool keep_crossing = false);","bool keep_crossing = false, double epsilon = 0.0, int legal_count = 0);"),
    ("bool semantic_inclusive_ = false;","bool semantic_inclusive_ = false;\n    bool reference_ = false;")
])
change(root/"sampler.cpp",[
    ("bool keep_crossing) {","bool keep_crossing, double epsilon, int legal_count) {"),
    ("        if (r > 0 && (keep_crossing ? previous > s.top_p : cumulative > s.top_p)) break;","        if (r > 0 && s.top_p < 1.0f && (keep_crossing ? previous > s.top_p : cumulative > s.top_p)) break;\n        if (r > 0 && p / sum < epsilon) break;\n        if (legal_count > 0 && order[(size_t)r] >= legal_count) continue;"),
    ("    return c;\n}","    if (c.tokens.empty() && legal_count > 0) {\n        // The reference always retains the best legal column, even outside top-k/top-p.\n        const int bound = std::min(n, legal_count);\n        const auto best = std::max_element(scaled.begin(), scaled.begin()+bound);\n        c.tokens.push_back((int32_t)(best-scaled.begin()));\n        c.weights.push_back(1.0);\n    }\n    return c;\n}"),
    ('    const bool sglang = mode && std::strcmp(mode, "sglang") == 0;', '    const bool sglang = mode && std::strcmp(mode, "sglang") == 0;\n    reference_ = mode && std::strcmp(mode, "reference") == 0;'),
    ("&& !semantic_inclusive_ && !cap)","&& !semantic_inclusive_ && !cap && !reference_)"),
    ("candidates(logits, request_, semantic_inclusive_);","candidates(logits, request_, semantic_inclusive_, reference_ ? 1e-3 : 0.0);"),
    ("    const auto recent = history.end() - std::min<ptrdiff_t>(window_, (ptrdiff_t) history.size());","    const auto recent = history.end() - std::min<ptrdiff_t>(reference_ ? 16 : window_, (ptrdiff_t) history.size());\n    if (reference_) {\n        if (std::find(recent, history.end(), id) == history.end()) return id;\n        return token_ids_[(size_t)(std::max_element(logits.begin(), logits.end()) - logits.begin())];\n    }"),
    ("candidates(logits, residual_);","candidates(logits, residual_, false, 0.0, reference_ ? 1024 : 0);")
])
change(root/"synthesizer.cpp",[
    ("    Chunk chunk;\n    std::vector<std::vector<int32_t>> drawn;",'''    const char * sampler_mode = std::getenv("SPEECH_DRAMA3_SAMPLER");
    // The reference sampler's recent-main-token window starts empty, rather than with text prompt IDs.
    if (sampler_mode && std::strcmp(sampler_mode, "reference") == 0) mains.clear();
    Chunk chunk;
    std::vector<std::vector<int32_t>> drawn;''')
])
