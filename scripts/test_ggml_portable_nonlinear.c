/* Linked graph tests of reference scalar nonlinearities. */
#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void check(const char *name,int i,float x,double want){
    if(!isfinite(x)||fabs((double)x-want)>2e-7*fmax(1.,fabs(want))){
        fprintf(stderr,"%s[%d]: got %a want %a\n",name,i,(double)x,want);exit(1);
    }
    printf("%s[%d]=%a\n",name,i,(double)x);
}
int main(void){
    ggml_cpu_init();
    enum {N=16};
    const float data[N]={-100,-20,-5,-3,-1,-.5f,-.125f,0,.125f,.5f,1,3,5,10,20,100};
    struct ggml_init_params p={.mem_size=2*1024*1024,.mem_buffer=NULL,.no_alloc=false};
    struct ggml_context *ctx=ggml_init(p);
    if(!ctx)return 2;
    struct ggml_tensor *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,N,2);
    memcpy(x->data,data,sizeof(data));memcpy((char*)x->data+x->nb[1],data,sizeof(data));
    struct ggml_tensor *a=ggml_silu(ctx,x);
    struct ggml_tensor *b=ggml_soft_max(ctx,x);
    struct ggml_tensor *c=ggml_rms_norm(ctx,x,1e-5f);
    struct ggml_cgraph *g=ggml_new_graph(ctx);
    ggml_build_forward_expand(g,a);ggml_build_forward_expand(g,b);ggml_build_forward_expand(g,c);
    double squares=0,sum=0;
    for(int i=0;i<N;i++){squares+=(double)data[i]*data[i];sum+=exp((double)data[i]-100.);}
    for(int threads=1;threads<=4;threads*=2){
        if(ggml_graph_compute_with_ctx(ctx,g,threads)!=GGML_STATUS_SUCCESS)return 3;
        for(int row=0;row<2;row++)for(int i=0;i<N;i++){
            double v=data[i];
            check("silu",row*N+i,ggml_get_f32_1d(a,row*N+i),v/(1.+exp(-v)));
            check("softmax",row*N+i,ggml_get_f32_1d(b,row*N+i),exp(v-100.)/sum);
            check("rmsnorm",row*N+i,ggml_get_f32_1d(c,row*N+i),v/sqrt(squares/N+(double)1e-5f));
        }
    }
    ggml_free(ctx);puts("Linked nonlinear graph tests passed");return 0;
}
