"""Make the two main-token RNG draws explicit without changing the GCC historical assignment."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/"src/families/drama3/synthesizer.cpp"
s=p.read_text()
old="        const int32_t main = sampler.main(main_logits, mains, uniform(rng), uniform(rng));"
assert s.count(old)==1,"Apply after EOS tracing"
s=s.replace(old,"""        // Preserve the historical GCC right-to-left assignment, not the unspecified argument evaluation order.
        const double redraw_uniform = uniform(rng);
        const double first_uniform = uniform(rng);
        const int32_t main = sampler.main(main_logits, mains, first_uniform, redraw_uniform);""")
p.write_text(s)
