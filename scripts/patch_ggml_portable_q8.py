"""Opt-in portable Q8 quantizer and fixed-order dot accumulation in pinned GGML."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/"ggml/src/ggml-cpu"
header=Path(__file__).with_name("portable_q8_math.h").read_text()
(root/"creator-portable-q8.h").write_text(header)
p=root/"quants.c"
s=p.read_text()
anchor="void ggml_vec_dot_q8_0_q8_0_generic("
assert s.count(anchor)==1
start=s.index(anchor)
end=s.index("\n}\n",start)+3
original=s[start:end]
new=original.replace("float sumf = 0;","double sumf = 0;")
old="""        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));"""
assert new.count(old)==1
new=new.replace(old,"""        const int32_t sumi = creator_q8_integer_dot(x[ib].qs, y[ib].qs);
        sumf = creator_q8_accumulate(sumf, sumi, GGML_CPU_FP16_TO_FP32(x[ib].d), GGML_CPU_FP16_TO_FP32(y[ib].d));""")
new=new.replace("*s = sumf;","*s = (float)sumf;")
s=s[:start]+'#ifdef CREATOR_PORTABLE_Q8\n#include "creator-portable-q8.h"\n'+new+'\n#else\n'+original+'\n#endif\n'+s[end:]
p.write_text(s)
p=root/"ggml-cpu.c";s=p.read_text()
old="""        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)"""
new="""#ifdef CREATOR_PORTABLE_Q8
        .from_float               = quantize_row_q8_0_generic,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0_generic,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
#elif defined (__ARM_FEATURE_MATMUL_INT8)"""
# Keep the native registration as an intact alternate branch.
end="""
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif"""
assert s.count(old+end)==1
native=old+end
portable="""#ifdef CREATOR_PORTABLE_Q8
        .from_float               = quantize_row_q8_0_generic,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0_generic,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
#else
"""+native+"\n#endif"
s=s.replace(native,portable,1);p.write_text(s)
print("Installed compile-time portable Q8 trait dispatch. Native branch unchanged.")
