"""Trace exact prompt and generated codec codes without changing sampling."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/"src/families/drama3/synthesizer.cpp"
s=p.read_text()
def replace(old,new):
    global s
    if s.count(old)!=1: raise RuntimeError("Unexpected source: "+old)
    s=s.replace(old,new,1)
replace("    const int64_t n = (int64_t) rows.size() / width;", """    const int64_t n = (int64_t) rows.size() / width;
    if (trace_pacing()) {
        uint64_t hash = UINT64_C(14695981039346656037);
        for (const int32_t id : rows) {
            const uint32_t bits = (uint32_t) id;
            for (int shift = 0; shift < 32; shift += 8) {
                hash ^= (bits >> shift) & 255u;
                hash *= UINT64_C(1099511628211);
            }
        }
        std::fprintf(stderr, "PROMPT_TRACE rows=%lld width=%d hash=%016llx\\n", (long long)n, width, (unsigned long long)hash);
    }""")
replace("        frame.assign(1, main);", """        if (trace_pacing()) {
            std::fprintf(stderr, "CODE_TRACE frame=%lld main=%d codes=", (long long)step, (int)main);
            for (const auto id : codes) std::fprintf(stderr, "%d,", (int)id);
            std::fprintf(stderr, "\\n");
        }
        frame.assign(1, main);""")
p.write_text(s)
