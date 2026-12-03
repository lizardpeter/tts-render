"""Opt-in fixed-order FP64 accumulation for mixed-precision GGML dot products."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/"ggml/src/ggml-cpu"
p=root/"vec.cpp";s=p.read_text()
for name,x,y in [
    ("ggml_vec_dot_f32","x[i]","y[i]"),
    ("ggml_vec_dot_f16","GGML_CPU_FP16_TO_FP32(x[i])","GGML_CPU_FP16_TO_FP32(y[i])"),
    ("ggml_vec_dot_bf16","GGML_BF16_TO_FP32(x[i])","GGML_BF16_TO_FP32(y[i])"),
    ("ggml_vec_dot_f16_f32","GGML_CPU_FP16_TO_FP32(x[i])","y[i]")]:
    start=s.index("void "+name+"(")
    pos=s.index("{",start)+1
    assert s[start:pos].count("int nrc")==1
    code=f"""
#ifdef CREATOR_PORTABLE_MIXED
    {{
        assert(nrc == 1);
        double total = 0.0;
        for (int i = 0; i < n; ++i) {{
            const double product = (double)({x}) * (double)({y});
            total += product;
        }}
        *s = (float)total;
        return;
    }}
#endif
"""
    s=s[:pos]+code+s[pos:]
p.write_text(s)
p=root/"vec.h";s=p.read_text()
anchor="inline static void ggml_vec_dot_f16_unroll("
assert s.count(anchor)==1
pos=s.index("{",s.index(anchor))+1
s=s[:pos]+"""
#ifdef CREATOR_PORTABLE_MIXED
    for (int row = 0; row < GGML_VEC_DOT_UNROLL; ++row) {
        auto * lhs = (ggml_fp16_t *) ((char *) xv + row*xs);
        ggml_vec_dot_f16(n, s + row, 0, lhs, 0, y, 0, 1);
    }
    return;
#endif
"""+s[pos:]
p.write_text(s)
print("Installed F32/F16/BF16/F16-F32 and unrolled F16 portable dot paths.")
