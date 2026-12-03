"""Decode the exact same generated codes a second time, without streaming."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/"src/families/drama3/synthesizer.cpp"
s=p.read_text()
def replace(old,new):
    global s
    if s.count(old)!=1: raise RuntimeError("Upstream mismatch: "+old)
    s=s.replace(old,new,1)
replace("#include <algorithm>", "#include <algorithm>\n#include <cmath>\n#include <fstream>")
replace("    codec_.start_decoding();", """    const char * compare_flag = std::getenv("SPEECH_DRAMA3_COMPARE_CODEC");
    const bool compare_codec = compare_flag && std::strcmp(compare_flag, "1") == 0;
    std::vector<float> streamed;
    codec_.start_decoding();""")
replace("        sent = until;", """        if (compare_codec) streamed.insert(streamed.end(), audio.begin(), audio.end());
        sent = until;""")
replace("    return chunk;\n}\n\nEnding Synthesizer::synthesize", """    if (compare_codec && chunk.frames > 0 && !chunk.stopped) {
        const std::vector<float> whole = codec_.decode(chunk.codes, chunk.frames);
        if (whole.size() != streamed.size())
            throw std::runtime_error("Whole and streaming codec lengths differ");
        double energy = 0, error = 0, peak = 0;
        for (size_t i=0; i<whole.size(); ++i) {
            const double d = (double)whole[i] - streamed[i];
            energy += (double)whole[i]*whole[i];
            error += d*d;
            peak = std::max(peak, std::abs(d));
        }
        const double snr = 10*std::log10((energy+1e-30)/(error+1e-30));
        std::fprintf(stderr, "CODEC_COMPARE samples=%zu snr_db=%.6f peak_error=%.9f\\n",
            whole.size(), snr, peak);
        std::ofstream a("output/diagnostics/codec-whole.f32", std::ios::binary|std::ios::app);
        std::ofstream b("output/diagnostics/codec-streamed.f32", std::ios::binary|std::ios::app);
        a.write(reinterpret_cast<const char*>(whole.data()), whole.size()*sizeof(float));
        b.write(reinterpret_cast<const char*>(streamed.data()), streamed.size()*sizeof(float));
        if (!a || !b) throw std::runtime_error("Cannot write codec comparison");
    }
    return chunk;
}

Ending Synthesizer::synthesize""")
p.write_text(s)
