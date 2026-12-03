"""Test the actual shared portable Q8 arithmetic with exact integer/dyadic oracles."""
import os,subprocess,tempfile,sys
from pathlib import Path
header=Path(__file__).resolve().with_name("portable_q8_math.h")
source=r'''
#include "portable_q8_math.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    int8_t x[32],y[32];
    memset(x,127,32);memset(y,127,32);
    assert(creator_q8_integer_dot(x,y)==516128);
    memset(x,-128,32);memset(y,-128,32);
    assert(creator_q8_integer_dot(x,y)==524288);
    memset(y,127,32);
    assert(creator_q8_integer_dot(x,y)==-520192);
    for(int i=0;i<32;i++){x[i]=(int8_t)(i-16);y[i]=1;}
    assert(creator_q8_integer_dot(x,y)==-16);
    assert(creator_q8_accumulate(0,16,0.5f,0.25f)==2.);
    assert(creator_q8_accumulate(2,-16,0.5f,0.25f)==0.);
    assert(creator_q8_accumulate(0,1,0x1p-24f,0x1p-24f)==0x1p-48);
    double total=0;
    for(int i=0;i<4096;i++) total=creator_q8_accumulate(total,(i%17)-8,0.125f,0.0625f);
    assert(total==-35./128.);
    printf("8 portable Q8 arithmetic checks passed; signature=%a\n",total);
}
'''
# 4096 = 240*17 + 16, remainder -8..7 = -8, not -35.
source=source.replace("-35./128.","-8./128.")
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/"test.c";p.write_text(source)
    results=[]
    for flags in (["-O0"],["-O3"],["-O3","-march=native"]):
        b=Path(tmp)/"test"
        subprocess.run([os.environ.get("CC","cc"),"-std=c11",*flags,"-fno-fast-math","-ffp-contract=off","-I",str(header.parent),str(p),"-o",str(b)],check=True)
        results.append(subprocess.check_output([str(b)],text=True))
    assert len(set(results))==1,results
    print(results[0],end="")
