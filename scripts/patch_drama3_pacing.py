"""Opt-in experimental short-narration mode and frame accounting for pinned speech.cpp."""
from pathlib import Path
import sys

p = Path(sys.argv[1]) / "src/families/drama3/synthesizer.cpp"
s = p.read_text()

def replace(old, new):
    global s
    if s.count(old) != 1:
        raise RuntimeError(f"Unexpected upstream source: {old!r}")
    s = s.replace(old, new, 1)

replace("#include <algorithm>", "#include <algorithm>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <stdexcept>")
replace("namespace {\n", """namespace {

bool trace_pacing() {
    const char * flag = std::getenv("SPEECH_DRAMA3_TRACE");
    return flag && std::strcmp(flag, "1") == 0;
}
""")
replace("    std::vector<std::string> chunks = split_text(r.text, chunk_bytes_, chunk_speakers_);", """    std::vector<std::string> chunks = split_text(r.text, chunk_bytes_, chunk_speakers_);
    const char * mode = std::getenv("SPEECH_DRAMA3_CHUNK_MODE");
    // Opt-in only for bounded single-speaker narration. Existing prompt/row
    // validation below still applies; never bypass the model context limit.
    const bool single = mode && std::strcmp(mode, "single") == 0;
    const bool automatic = !mode || std::strcmp(mode, "auto") == 0;
    const bool short_untagged = r.text.size() <= 1024 && r.text.find("<|speaker:") == std::string::npos;
    if (single || (automatic && short_untagged)) {
        if (r.text.size() > 1024 || r.text.find("<|speaker:") != std::string::npos)
            throw std::invalid_argument("single-chunk pacing experiment requires short untagged narration");
        chunks = {r.text};
    }
    if (trace_pacing()) std::fprintf(stderr, "PACING_PLAN bytes=%zu limit=%zu chunks=%zu\\n",
        r.text.size(), (size_t) chunk_bytes_, chunks.size());""")
replace("    Ending ending = Ending::Complete;\n    for (const std::string & text : chunks) {", """    Ending ending = Ending::Complete;
    size_t trace_chunk = 0;
    size_t trace_samples = 0;
    for (const std::string & text : chunks) {""")
replace("        const Chunk chunk = speak(rows, head, r, sampler, rng, sink);", """        if (trace_pacing()) std::fprintf(stderr, "PACING_CHUNK_BEGIN index=%zu sample=%zu bytes=%zu rows=%zu\\n",
            trace_chunk, trace_samples, text.size(), rows.size() / prompt_.width());
        const Chunk chunk = speak(rows, head, r, sampler, rng, sink);
        if (trace_pacing()) std::fprintf(stderr, "PACING_CHUNK_END index=%zu frames=%lld ended=%d stopped=%d\\n",
            trace_chunk, (long long) chunk.frames, (int) chunk.ended, (int) chunk.stopped);
        trace_samples += (size_t) chunk.frames * codec_.hop();
        ++trace_chunk;""")
replace("        const std::vector<float> audio = codec_.decode_more(codes, count);", """        const std::vector<float> audio = codec_.decode_more(codes, count);
        if (trace_pacing()) {
            const size_t expected = (size_t) count * codec_.hop();
            std::fprintf(stderr, "PACING_WINDOW first=%lld frames=%lld samples=%zu expected=%zu\\n",
                (long long) sent, (long long) count, audio.size(), expected);
            if (audio.size() != expected)
                throw std::runtime_error("Drama 3 codec emitted an incorrect number of samples");
        }""")
p.write_text(s)
print("Installed opt-in short narration and frame accounting.")
