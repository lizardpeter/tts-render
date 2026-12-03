/* Exercises linked GGML CPU kernels and graph dispatch, not only standalone arithmetic. */
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static void equal(const char *name,float got,float want) {
    if(got!=want) { fprintf(stderr,"%s: got %a expected %a\n",name,(double)got,(double)want);exit(1); }
    printf("%s: %a\n",name,(double)got);
}
int main(void) {
    ggml_cpu_init();
    enum { N=64 };
    float a[N]={0},b[N]={0};
    ggml_fp16_t ah[N],bh[N];
    ggml_bf16_t ab[N],bb[N];
    float result;
    a[0]=32768.f;a[1]=1.f;a[2]=-32768.f;
    b[0]=32768.f;b[1]=1.f;b[2]=32768.f;
    for(int i=0;i<N;i++){
        ah[i]=ggml_fp32_to_fp16(a[i]);bh[i]=ggml_fp32_to_fp16(b[i]);
        ab[i]=ggml_fp32_to_bf16(a[i]);bb[i]=ggml_fp32_to_bf16(b[i]);
    }
    ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot(N,&result,0,a,0,b,0,1);
    equal("f32-dot",result,1.f);
    ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot(N,&result,0,ah,0,bh,0,1);
    equal("f16-dot",result,1.f);
    ggml_get_type_traits_cpu(GGML_TYPE_BF16)->vec_dot(N,&result,0,ab,0,bb,0,1);
    equal("bf16-dot",result,1.f);
    const struct ggml_type_traits_cpu *q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    size_t size=ggml_row_size(GGML_TYPE_Q8_0,N);
    void *qa=malloc(size),*qb=malloc(size);
    if(!qa||!qb)return 2;
    for(int i=0;i<N;i++){a[i]=127.f;b[i]=i<32?127.f:-127.f;}
    q8->from_float(a,qa,N);q8->from_float(b,qb,N);
    q8->vec_dot(N,&result,0,qa,0,qb,0,1);
    equal("q8-cancel",result,0.f);
    q8->vec_dot(N,&result,0,qa,0,qa,0,1);
    equal("q8-positive",result,1032256.f);
    free(qa);free(qb);
    struct ggml_init_params params={.mem_size=2*1024*1024,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(params);
    if(!ctx)return 3;
    struct ggml_tensor *w=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,N,2);
    struct ggml_tensor *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,N,2);
    memcpy(w->data,ah,sizeof(ah));memcpy((char*)w->data+w->nb[1],ah,sizeof(ah));
    for(int i=0;i<N;i++)b[i]=ggml_fp16_to_fp32(bh[i]);
    memcpy(x->data,b,sizeof(b));memcpy((char*)x->data+x->nb[1],b,sizeof(b));
    struct ggml_tensor *y=ggml_mul_mat(ctx,w,x);
    ggml_mul_mat_set_prec(y,GGML_PREC_F32);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    for(int threads=1;threads<=4;threads*=2){
        if(ggml_graph_compute_with_ctx(ctx,graph,threads)!=GGML_STATUS_SUCCESS)return 4;
        for(int i=0;i<4;i++)equal("mixed-graph",ggml_get_f32_1d(y,i),1.f);
    }
    ggml_free(ctx);
    puts("All linked mixed-precision and Q8 checks passed");
    return 0;
}
