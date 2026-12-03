"""Reference scalar nonlinearity and RMS reduction, opt-in, pinned GGML."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/"ggml/src/ggml-cpu"
p=root/"vec.cpp";s=p.read_text()
def insert(sig,code):
    global s
    assert s.count(sig)==1,sig
    pos=s.index(sig)+len(sig)
    s=s[:pos]+"\n#ifdef CREATOR_PORTABLE_NONLINEAR\n    {\n"+code+"\n    }\n#endif\n"+s[pos:]
insert("void ggml_vec_silu_f32(const int n, float * y, const float * x) {","""        for (int i = 0; i < n; ++i) {
            const double v = x[i];
            if (v >= 0) y[i] = (float)(v / (1.0 + exp(-v)));
            else if (isinf(v)) y[i] = -0.0f;
            else {
                const double e = exp(v);
                y[i] = (float)((v * e) / (1.0 + e));
            }
        }
        return;""")
insert("ggml_float ggml_vec_soft_max_f32(const int n, float * y, const float * x, float max) {","""        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const float v = (float)exp((double)x[i] - (double)max);
            y[i] = v;
            sum += (double)v;
        }
        return (ggml_float)sum;""")
p.write_text(s)
p=root/"ops.cpp";s=p.read_text()
start=s.index("static void ggml_compute_forward_rms_norm_f32(")
end=s.index("\nvoid ggml_compute_forward_rms_norm(",start)
body=s[start:end]
old="sum += (ggml_float)(x[i00] * x[i00]);"
assert body.count(old)==1
body=body.replace(old,"""#ifdef CREATOR_PORTABLE_NONLINEAR
                    sum += (double)x[i00] * (double)x[i00];
#else
                    """+old+"""
#endif""")
old="""                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);"""
assert body.count(old)==1
body=body.replace(old,"""#ifdef CREATOR_PORTABLE_NONLINEAR
                const float scale = (float)(1.0/sqrt((double)sum/ne00 + (double)eps));
#else
"""+old+"\n#endif")
s=s[:start]+body+s[end:]
p.write_text(s)
print("Installed opt-in scalar SiLU, softmax and widened RMSNorm. System libm remains in use.")
