// Independent algebra/fragment validation derived from observed instruction
// dataflow. No vendor kernel body is included; not a performance benchmark.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t s){if(s!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(s));exit(2);}}
__device__ unsigned half2(float lo,float hi){unsigned r;asm("{.reg .b16 l,h; cvt.rn.f16.f32 l,%1; cvt.rn.f16.f32 h,%2; mov.b32 %0,{l,h};}":"=r"(r):"f"(lo),"f"(hi));return r;}
__device__ unsigned half_up(float x){unsigned r;asm("{.reg .b16 h; cvt.rp.f16.f32 h,%1; cvt.u32.u16 %0,h;}":"=r"(r):"f"(x));return r;}
__device__ unsigned signbit32(float x){return __float_as_uint(x)>>31;}
__global__ void probe(const int3* t,const int3* s,const int* threshold,unsigned* masks,unsigned* sourceHalf){
    unsigned lane=threadIdx.x,g=lane>>2,part=lane&3,tile=blockIdx.x;
    int3 qt=t[tile*32+lane],qs=s[tile*32+lane];
    int st=qt.x*qt.x+qt.y*qt.y+qt.z*qt.z,ss=qs.x*qs.x+qs.y*qs.y+qs.z*qs.z;
    float bias=float(-(st/2)-1);
    // Arithmetic right shift matches floor for signed odd values.
    int h=-((ss-threshold[tile])>>1);unsigned wh=half_up(float(h)*(1.f/2048));
    sourceHalf[tile*32+lane]=wh;
    unsigned tx=half2(float(qt.x),float(qt.y)),tz=half2(float(qt.z),2048.f);
    unsigned sx=half2(float(qs.x),float(qs.y)),sz=half2(float(qs.z),0.f)|(wh<<16);
    unsigned arow=g+16*(part>>1);
    unsigned aa0=__shfl_sync(0xffffffffu,tx,arow),aa1=__shfl_sync(0xffffffffu,tz,arow);
    unsigned ab0=__shfl_sync(0xffffffffu,tx,arow+8),ab1=__shfl_sync(0xffffffffu,tz,arow+8);
    unsigned aa=(part&1)?aa1:aa0,ab=(part&1)?ab1:ab0;
    float c0=__shfl_sync(0xffffffffu,bias,arow),c1=__shfl_sync(0xffffffffu,bias,arow+8);
    unsigned lo=0,hi=0;
    #pragma unroll
    for(unsigned j=0;j<8;j++){
        unsigned source=16*((g&3)>>1)+2*(7-j)+(g&1);
        unsigned bx=__shfl_sync(0xffffffffu,sx,source),bz=__shfl_sync(0xffffffffu,sz,source);
        unsigned bb=(part&1)?bz:bx;
        if((part>>1)!=(g>>2))bb=0;
        float d0,d1,d2,d3;
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%8,%8};"
            :"=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3):"r"(aa),"r"(ab),"r"(bb),"f"(c0),"f"(c1));
        lo=(lo<<1)|signbit32(d1);lo=(lo<<1)|signbit32(d0);
        hi=(hi<<1)|signbit32(d3);hi=(hi<<1)|signbit32(d2);
    }
    unsigned packed=lo|(hi<<16),from=4*(lane&7)+2*(lane>>4);
    unsigned u=__shfl_sync(0xffffffffu,packed,from),v=__shfl_sync(0xffffffffu,packed,from+1);
    unsigned result;
    if(lane&8)result=(u>>16)|(v&0xffff0000u);
    else result=(u&0xffffu)|(v<<16);
    masks[tile*32+lane]=~result;
}
double decodeHalf(unsigned h){unsigned e=(h>>10)&31,m=h&1023;double x=std::ldexp(double((e?1024:0)+m),e?int(e)-25:-24);return h&0x8000?-x:x;}
int main(){
    const int tiles=8192;std::mt19937 rng(20261203);std::uniform_int_distribution<int> coord(-2048,2047),kdist(0,4000000);
    std::vector<int3> t(tiles*32),s(tiles*32);std::vector<int> k(tiles);
    for(int p=0;p<tiles;p++){k[p]=kdist(rng);for(int i=0;i<32;i++){t[p*32+i]=make_int3(coord(rng),coord(rng),coord(rng));s[p*32+i]=make_int3(coord(rng),coord(rng),coord(rng));}}
    // Deliberately include identical points, extrema, parity-sensitive thresholds.
    for(int p=0;p<32;p++){k[p]=p;for(int i=0;i<32;i++){t[p*32+i]=make_int3(i-16,p-16,0);s[p*32+i]=make_int3(i-16,p-16,0);}}
    for(int i=0;i<32;i++){t[32*32+i]=make_int3(-2048,2047,-2048);s[32*32+i]=make_int3(2047,-2048,2047);}k[32]=0;
    int3 *dt,*ds;int* dk;unsigned *dm,*dw;check(cudaMalloc(&dt,t.size()*sizeof(int3)));check(cudaMalloc(&ds,s.size()*sizeof(int3)));
    check(cudaMalloc(&dk,k.size()*4));check(cudaMalloc(&dm,t.size()*4));check(cudaMalloc(&dw,t.size()*4));
    check(cudaMemcpy(dt,t.data(),t.size()*sizeof(int3),cudaMemcpyHostToDevice));check(cudaMemcpy(ds,s.data(),s.size()*sizeof(int3),cudaMemcpyHostToDevice));check(cudaMemcpy(dk,k.data(),k.size()*4,cudaMemcpyHostToDevice));
    probe<<<tiles,32>>>(dt,ds,dk,dm,dw);check(cudaGetLastError());std::vector<unsigned> mask(t.size()),wh(t.size());check(cudaMemcpy(mask.data(),dm,mask.size()*4,cudaMemcpyDeviceToHost));check(cudaMemcpy(wh.data(),dw,wh.size()*4,cudaMemcpyDeviceToHost));
    uint64_t different=0,positive=0,zero=0,halfChecks=0;
    for(int p=0;p<tiles;p++)for(int j=0;j<32;j++){
        int3 b=s[p*32+j];int ss=b.x*b.x+b.y*b.y+b.z*b.z,h=-int(std::floor(double(ss-k[p])/2));
        double exact=double(h)/2048,w=decodeHalf(wh[p*32+j]);unsigned prev=wh[p*32+j];prev=(prev&0x8000)?prev+1:prev?prev-1:0x8001;
        if(!(w>=exact&&decodeHalf(prev)<exact)){fprintf(stderr,"RU half check failed\n");return 1;}halfChecks++;
        for(int i=0;i<32;i++){
            int3 a=t[p*32+i];int st=a.x*a.x+a.y*a.y+a.z*a.z;
            double score=double(a.x)*b.x+double(a.y)*b.y+double(a.z)*b.z+2048*w-(st/2)-1;
            bool expected=score>=0,actual=(mask[p*32+i]>>j)&1;
            positive+=expected;zero+=score==0;
            if(expected!=actual){if(different<4)fprintf(stderr,"tile%d row%d col%d score%.17g mask%x\n",p,i,j,score,mask[p*32+i]);different++;}
        }
    }
    printf("{\"tiles\":%d,\"pairs\":%llu,\"mask_bit_mismatches\":%llu,\"half_up_checks\":%llu,\"nonnegative_scores\":%llu,\"zero_scores\":%llu}\n",tiles,(unsigned long long)tiles*1024,(unsigned long long)different,(unsigned long long)halfChecks,(unsigned long long)positive,(unsigned long long)zero);
    cudaFree(dt);cudaFree(ds);cudaFree(dk);cudaFree(dm);cudaFree(dw);return different?1:0;
}
