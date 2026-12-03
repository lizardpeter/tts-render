"""Instrument generated semantic tokens and unmodified EOS logits for diagnosis."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/"src/families/drama3/synthesizer.cpp"
s=p.read_text()
def replace(old,new):
    global s
    if s.count(old)!=1: raise RuntimeError("Upstream mismatch: "+old)
    s=s.replace(old,new,1)
replace("    int windows = 0;", """    int windows = 0;
    const char * trace_eos_flag = std::getenv("SPEECH_DRAMA3_TRACE_EOS");
    const bool trace_eos = trace_eos_flag && std::strcmp(trace_eos_flag, "1") == 0;
    const auto trace_ids = trace_eos ? m_.i32_array("drama3.output.token_ids") : std::vector<int32_t>{};
    const auto eos_it = std::find(trace_ids.begin(), trace_ids.end(), eos_);
    if (trace_eos && eos_it == trace_ids.end())
        throw std::runtime_error("EOS not in output token map");
    const size_t eos_index = (size_t)(eos_it - trace_ids.begin());""")
replace("        const int32_t main = sampler.main(text_.logits(last), mains, uniform(rng), uniform(rng));", """        const auto main_logits = text_.logits(last);
        const int32_t main = sampler.main(main_logits, mains, uniform(rng), uniform(rng));
        if (trace_eos) {
            if (main_logits.size() != trace_ids.size())
                throw std::runtime_error("EOS trace token map length mismatch");
            const float e = main_logits[eos_index];
            const float best = *std::max_element(main_logits.begin(), main_logits.end());
            const size_t rank = 1 + std::count_if(main_logits.begin(), main_logits.end(),
                [e](float v) { return v > e; });
            std::fprintf(stderr, "EOS_TRACE frame=%lld selected=%d eos=%d rank=%zu gap=%.6f\\n",
                (long long)step, (int)main, (int)eos_, rank, (double)(best-e));
        }""")
p.write_text(s)
