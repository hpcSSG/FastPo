// Independent screening microbenchmark. OpenMM-style warp32x32 geometry
// traversal; original HMMA implementation follows NVIDIA PTX fragment layout.
// No force, charge/LJ parameters, exceptions, or vendor device implementation.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "tensor.cuh"

using U64=uint64_t;
struct Header {char magic[8];U64 n,m,l;float cutoff,box[3];U64 masks;};
static_assert(sizeof(Header)==56,"fixture header layout");
static void ck(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> std::vector<T> read(std::ifstream& f,U64 count) {
    std::vector<T> v(count);f.read(reinterpret_cast<char*>(v.data()),count*sizeof(T));
    if(!f)throw std::runtime_error("Truncated fixture");return v;
}
template<class T> T* upload(const std::vector<T>& v) {
    T* p;ck(cudaMalloc(&p,v.size()*sizeof(T)));ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
__device__ __forceinline__ float3 mic(float4 a,float4 b,float3 box) {
    float3 d=make_float3(b.x-a.x,b.y-a.y,b.z-a.z);
    d.x-=floorf(d.x/box.x+.5f)*box.x;d.y-=floorf(d.y/box.y+.5f)*box.y;d.z-=floorf(d.z/box.z+.5f)*box.z;return d;
}
__device__ __forceinline__ bool inside(float4 a,float4 b,float3 box,float cutoff2) {
    float3 d=mic(a,b,box);float r2=d.x*d.x+d.y*d.y+d.z*d.z;return r2<cutoff2;
}

// Fixed 4 CTAs/SM, block256: each warp handles a contiguous range of 32x32 tiles.
// This extracts native OpenMM's geometry/traversal, not its full neighbor builder.
__global__ void openmm_filter(const float4* xyz,const int* targets,const U64* offsets,
        const int* neighbors,const U64* maskOffsets,const uint2* tasks,U64 ntasks,
        float3 box,float cutoff2,unsigned* output) {
    int lane=threadIdx.x&31;U64 warp=(U64(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    U64 warps=U64(gridDim.x)*blockDim.x/32;
    for(U64 it=warp*ntasks/warps;it<(warp+1)*ntasks/warps;it++) {
        uint2 task=tasks[it];unsigned p=task.x,chunk=task.y/2,half=task.y&1;
        U64 blocks=(offsets[p+1]-offsets[p])/32;
        int ia=targets[U64(p)*64+half*32+lane],ib=neighbors[offsets[p]+U64(chunk)*32+lane];
        float4 a=ia>=0?xyz[ia]:make_float4(0,0,0,0),b=ib>=0?xyz[ib]:make_float4(0,0,0,0);
        unsigned mask=0;
        #pragma unroll 1
        for(int step=0;step<32;step++) {
            if(ia>=0&&ib>=0&&inside(a,b,box,cutoff2))mask|=1u<<((lane+step)&31);
            b.x=__shfl_sync(0xffffffffu,b.x,(lane+1)&31);b.y=__shfl_sync(0xffffffffu,b.y,(lane+1)&31);
            b.z=__shfl_sync(0xffffffffu,b.z,(lane+1)&31);ib=__shfl_sync(0xffffffffu,ib,(lane+1)&31);
        }
        output[maskOffsets[p]+U64(half*32+lane)*blocks+chunk]=mask;
    }
}

// cuPo-inspired structural mapping: one piece/CTA,512 threads, shared staged
// coordinates,352-neighbor batches, warp HMMA, compact masks, then exact refine.
// The private cuPo lane mapping/encoding is not known; this is not its source.
template<int MODE> __global__ void piece_filter(const float4* xyz,const int* targets,
        const U64* offsets,const int* neighbors,const U64* maskOffsets,float3 box,float cutoff,unsigned* output) {
    extern __shared__ __align__(16) unsigned char storage[];
    float4* pos=reinterpret_cast<float4*>(storage); //736 slots:352+352+32padding
    unsigned* masks=reinterpret_cast<unsigned*>(storage+736*16); //64*11 slots
    uint2* queue=reinterpret_cast<uint2*>(masks+64*11);
    uint4* packed=reinterpret_cast<uint4*>(queue+64*11);
    unsigned* norms=reinterpret_cast<unsigned*>(packed+736);
    unsigned* prefix=norms+736;
    unsigned* warpPrefix=prefix+1025;
    __shared__ unsigned count;
    __shared__ unsigned safeBatch;
    const unsigned p=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    U64 start=offsets[p],end=offsets[p+1],totalBlocks=(end-start)/32;
    float4 anchor=xyz[targets[U64(p)*64]];
    for(unsigned i=tid;i<64;i+=512) {int id=targets[U64(p)*64+i];pos[i]=id>=0?xyz[id]:make_float4(0,0,0,0);}
    __syncthreads();
    for(U64 batch=start;batch<end;batch+=352) {
        unsigned nb=unsigned((end-batch)/32);nb=nb<11?nb:11;
        unsigned slots=64*nb;
        for(unsigned i=tid;i<nb*32;i+=512){int id=neighbors[batch+i];pos[352+i]=id>=0?xyz[id]:make_float4(0,0,0,0);}
        if(tid==0){count=0;safeBatch=box.x>=16*cutoff&&box.y>=16*cutoff&&box.z>=16*cutoff;}
        __syncthreads();
        if(MODE==3||MODE==5||MODE==6) {
            // Shared prepacking amortizes coordinate conversion/fragment assembly
            // over the entire64x352 batch instead of re-shuffling for each MMA.
            unsigned at=tid<64?tid:352+tid-64;
            bool valid=tid<64+nb*32;
            float4 v=valid?pos[at]:make_float4(0,0,0,0);
            float3 d=valid?mic(anchor,v,box):make_float3(0,0,0);float inv=1.f/cutoff;
            float x=d.x*inv,y=d.y*inv,z=d.z*inv;
            bool idValid=tid<64?targets[U64(p)*64+tid]>=0:(valid&&neighbors[batch+tid-64]>=0);
            if(!idValid)x=y=z=0;
            bool safe=!valid||(fabsf(x)<=4&&fabsf(y)<=4&&fabsf(z)<=4&&
                fabsf(v.x)<=1024*cutoff&&fabsf(v.y)<=1024*cutoff&&fabsf(v.z)<=1024*cutoff&&
                fabsf(anchor.x)<=1024*cutoff&&fabsf(anchor.y)<=1024*cutoff&&fabsf(anchor.z)<=1024*cutoff);
            if(!__all_sync(0xffffffffu,safe)&&lane==0)atomicExch(&safeBatch,0);
            if(valid) {
                float norm=x*x+y*y+z*z;
                packed[at]=make_uint4(fastpoHalf2(x,y),fastpoHalf2(z,norm),fastpoHalf2(-2*x,-2*y),fastpoHalf2(-2*z,1));
                norms[at]=fastpoHalf2(norm,0);
            }
            __syncthreads();
            for(unsigned task=warp;task<4*nb*4;task+=16) {
                unsigned rowBase=(task/(nb*4))*16,colBase=(task%(nb*4))*8;
                unsigned g=lane>>2,t=lane&3;
                unsigned row0=rowBase+g,row1=row0+8,bc=352+colBase+g;
                // A=[x,y,z,normA,1,0,0,0], B=[-2x,-2y,-2z,1,normB,0,0,0].
                // HMMA directly forms the distance estimate; no per-output norm loads.
                unsigned ar0=t==0?packed[row0].x:t==1?packed[row0].y:t==2?0x3c00u:0;
                unsigned ar1=t==0?packed[row1].x:t==1?packed[row1].y:t==2?0x3c00u:0;
                unsigned br=t==0?packed[bc].z:t==1?packed[bc].w:t==2?norms[bc]:0;
                float d0=0,d1=0,d2=0,d3=0;
                if(safeBatch)asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
                    :"=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3):"r"(ar0),"r"(ar1),"r"(br),"f"(0.f));
                bool vb0=neighbors[batch+colBase+2*t]>=0,vb1=neighbors[batch+colBase+2*t+1]>=0;
                bool va0=targets[U64(p)*64+row0]>=0,va1=targets[U64(p)*64+row1]>=0;
                unsigned lo=unsigned(va0&&vb0&&(!safeBatch||!(d0>1.25f)))|
                    (unsigned(va0&&vb1&&(!safeBatch||!(d1>1.25f)))<<1);
                unsigned hi=unsigned(va1&&vb0&&(!safeBatch||!(d2>1.25f)))|
                    (unsigned(va1&&vb1&&(!safeBatch||!(d3>1.25f)))<<1);
                lo=fastpoQuartetOr(lo<<(2*t));hi=fastpoQuartetOr(hi<<(2*t));
                if(t==0) {reinterpret_cast<unsigned char*>(masks)[row0*nb*4+colBase/8]=lo;
                          reinterpret_cast<unsigned char*>(masks)[row1*nb*4+colBase/8]=hi;}
            }
        }
        else for(unsigned tile=warp;tile<2*nb;tile+=16) {
            unsigned row=(tile/nb)*32+lane,col=tile%nb;
            int ia=targets[U64(p)*64+row],ib=neighbors[batch+col*32+lane];
            float4 a=pos[row],b=pos[352+col*32+lane];unsigned mask=0;
            if(MODE==0) {
                for(int step=0;step<32;step++) {
                    if(ia>=0&&ib>=0&&inside(a,b,box,cutoff*cutoff))mask|=1u<<((lane+step)&31);
                    b.x=__shfl_sync(0xffffffffu,b.x,(lane+1)&31);b.y=__shfl_sync(0xffffffffu,b.y,(lane+1)&31);
                    b.z=__shfl_sync(0xffffffffu,b.z,(lane+1)&31);ib=__shfl_sync(0xffffffffu,ib,(lane+1)&31);
                }
            } else {
                float3 da=mic(anchor,a,box),db=mic(anchor,b,box);float inv=1.f/cutoff;
                float4 na=ia>=0?make_float4(da.x*inv,da.y*inv,da.z*inv,0):make_float4(0,0,0,0);
                float4 nn=ib>=0?make_float4(db.x*inv,db.y*inv,db.z*inv,0):make_float4(0,0,0,0);
                bool safe=box.x>=16*cutoff&&box.y>=16*cutoff&&box.z>=16*cutoff&&
                    fabsf(a.x)<=1024*cutoff&&fabsf(a.y)<=1024*cutoff&&fabsf(a.z)<=1024*cutoff&&
                    fabsf(b.x)<=1024*cutoff&&fabsf(b.y)<=1024*cutoff&&fabsf(b.z)<=1024*cutoff&&
                    fabsf(anchor.x)<=1024*cutoff&&fabsf(anchor.y)<=1024*cutoff&&fabsf(anchor.z)<=1024*cutoff;
                mask=__all_sync(0xffffffffu,safe)?fastpoScreenMask(na,nn,lane,MODE==4?1:MODE):0xffffffffu;
                unsigned valid=__ballot_sync(0xffffffffu,ib>=0);mask&=valid;if(ia<0)mask=0;
            }
            masks[row*nb+col]=mask;
        }
        __syncthreads();
        if(MODE!=0) {
            // Warp-aggregated allocation of compact (row/chunk, candidate-mask) records.
            for(unsigned round=0;round<slots;round+=512) {
                unsigned at=round+tid,m=at<slots?masks[at]:0;
                unsigned active=__ballot_sync(0xffffffffu,m!=0),base=0;
                if(lane==0&&active)base=atomicAdd(&count,__popc(active));
                base=__shfl_sync(0xffffffffu,base,0);
                if(m)queue[base+__popc(active&((1u<<lane)-1))]=make_uint2(at,m);
            }
            __syncthreads();
            for(unsigned i=tid;i<slots;i+=512)masks[i]=0;
            __syncthreads();
            // Distribute compact records to512 workers; exact FP32/PBC predicate
            // makes final output bit-for-bit comparable with openmm_filter.
            if(MODE==6) {
                // Pair-rank workers: prefix counts of compact masks, binary
                // search record by rank, POPC-select its bit. This follows the
                // work-allocation mechanisms visible in cuPo SASS more closely
                // than assigning one variable-length mask record per thread.
                unsigned q0=2*tid,c0=q0<count?__popc(queue[q0].y):0,c1=q0+1<count?__popc(queue[q0+1].y):0;
                unsigned sum=c0+c1;
                for(int k=1;k<32;k*=2){unsigned prev=__shfl_up_sync(0xffffffffu,sum,k);if(lane>=k)sum+=prev;}
                if(lane==31)warpPrefix[warp]=sum;
                __syncthreads();
                if(warp==0) {
                    unsigned v=lane<16?warpPrefix[lane]:0;
                    for(int k=1;k<32;k*=2){unsigned prev=__shfl_up_sync(0xffffffffu,v,k);if(lane>=k)v+=prev;}
                    if(lane<16)warpPrefix[lane]=v;
                }
                __syncthreads();
                unsigned base=(warp?warpPrefix[warp-1]:0)+sum-c0-c1;
                if(q0<=count)prefix[q0]=base;
                if(q0+1<=count)prefix[q0+1]=base+c0;
                __syncthreads();
                for(unsigned rank=tid;rank<warpPrefix[15];rank+=512) {
                    unsigned left=0,right=count;
                    while(left+1<right){unsigned mid=(left+right)/2;if(prefix[mid]<=rank)left=mid;else right=mid;}
                    uint2 rec=queue[left];unsigned k=rank-prefix[left],bits=rec.y,bit=0;
                    for(int shift=16;shift;shift/=2) {
                        unsigned lowMask=(1u<<shift)-1,nlow=__popc(bits&lowMask);
                        if(k>=nlow){k-=nlow;bits>>=shift;bit+=shift;}else bits&=lowMask;
                    }
                    unsigned row=rec.x/nb,col=rec.x%nb;
                    if(inside(pos[row],pos[352+col*32+bit],box,cutoff*cutoff))atomicOr(&masks[rec.x],1u<<bit);
                }
            }
            else for(unsigned q=tid;q<count;q+=512) {
                uint2 rec=queue[q];unsigned row=rec.x/nb,col=rec.x%nb,bits=rec.y,result=0;
                if(MODE>=4)result=bits;
                else while(bits) {unsigned bit=__ffs(bits)-1;bits&=bits-1;
                    if(inside(pos[row],pos[352+col*32+bit],box,cutoff*cutoff))result|=1u<<bit;
                }
                masks[rec.x]=result;
            }
            __syncthreads();
        }
        for(unsigned i=tid;i<slots;i+=512)output[maskOffsets[p]+U64(i/nb)*totalBlocks+(batch-start)/32+i%nb]=masks[i];
        __syncthreads();
    }
}

int main(int argc,char** argv) {try {
    if(argc<3)throw std::runtime_error("usage: screen fixture.bin output.json [warmup=20] [calls=60]");
    int warmup=argc>3?atoi(argv[3]):20,calls=argc>4?atoi(argv[4]):60;
    if(warmup<0||calls<1)throw std::runtime_error("Invalid sample count");
    std::ifstream f(argv[1],std::ios::binary);Header h;f.read(reinterpret_cast<char*>(&h),sizeof(h));
    if(!f||memcmp(h.magic,"SCRN0001",8)||h.cutoff<1.e-6f||h.cutoff>1.e6f)throw std::runtime_error("Invalid/unsupported fixture");
    auto xyz=read<float4>(f,h.n);auto targets=read<int>(f,h.m*64);auto offsets=read<U64>(f,h.m+1);
    auto neighbors=read<int>(f,h.l);auto mo=read<U64>(f,h.m+1);
    if(offsets.back()!=h.l||mo.back()!=h.masks||!h.m)throw std::runtime_error("Invalid offsets");
    std::vector<uint2> tasks;
    for(U64 p=0;p<h.m;p++) {
        U64 nb=(offsets[p+1]-offsets[p])/32;
        if((offsets[p+1]-offsets[p])%32||mo[p+1]-mo[p]!=64*nb)throw std::runtime_error("Invalid tile padding");
        for(U64 j=0;j<nb;j++)for(unsigned half=0;half<2;half++)tasks.push_back(make_uint2(p,2*j+half));
    }
    float4* dx=upload(xyz);int* dt=upload(targets);U64* od=upload(offsets);int* dn=upload(neighbors);U64* md=upload(mo);uint2* td=upload(tasks);
    unsigned* out;ck(cudaMalloc(&out,h.masks*4));std::vector<unsigned> gold(h.masks),value(h.masks);
    cudaDeviceProp prop;ck(cudaGetDeviceProperties(&prop,0));int nativeGrid=4*prop.multiProcessorCount;
    const unsigned shared=48640;float3 box=make_float3(h.box[0],h.box[1],h.box[2]);
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    auto launch=[&](int mode) {
        if(mode==0)openmm_filter<<<nativeGrid,256>>>(dx,dt,od,dn,md,td,tasks.size(),box,h.cutoff*h.cutoff,out);
        else if(mode==1)piece_filter<0><<<h.m,512,shared>>>(dx,dt,od,dn,md,box,h.cutoff,out);
        else if(mode==2)piece_filter<1><<<h.m,512,shared>>>(dx,dt,od,dn,md,box,h.cutoff,out);
        else if(mode==3)piece_filter<2><<<h.m,512,shared>>>(dx,dt,od,dn,md,box,h.cutoff,out);
        else if(mode==4)piece_filter<3><<<h.m,512,shared>>>(dx,dt,od,dn,md,box,h.cutoff,out);
        else if(mode==5)piece_filter<4><<<h.m,512,shared>>>(dx,dt,od,dn,md,box,h.cutoff,out);
        else if(mode==6)piece_filter<5><<<h.m,512,shared>>>(dx,dt,od,dn,md,box,h.cutoff,out);
        else piece_filter<6><<<h.m,512,shared>>>(dx,dt,od,dn,md,box,h.cutoff,out);
        ck(cudaGetLastError());
    };
    const char* names[]={"openmm-warp","piece-fp32","piece-scalar-mask","piece-hmma-shuffle","piece-hmma-packed","scalar-prescreen-only","hmma-prescreen-only","piece-hmma-pair-workers"};
    std::ofstream result(argv[2]);result<<"{\"atoms\":"<<h.n<<",\"pieces\":"<<h.m<<",\"masks\":"<<h.masks
        <<",\"padded_pairs\":"<<h.masks*32<<",\"device\":\""<<prop.name<<"\",\"sm_count\":"<<prop.multiProcessorCount
        <<",\"warmup\":"<<warmup<<",\"calls\":"<<calls<<",\"records\":[";
    for(int mode=0;mode<8;mode++) {
        const bool exact=mode<5||mode==7;
        ck(cudaMemset(out,0xff,h.masks*4));launch(mode);ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(value.data(),out,h.masks*4,cudaMemcpyDeviceToHost));
        U64 mismatches=0,accepted=0,falseNegativeWords=0;
        if(mode==0)gold=value;
        for(U64 i=0;i<h.masks;i++){mismatches+=value[i]!=gold[i];accepted+=__builtin_popcount(value[i]);falseNegativeWords+=(gold[i]&~value[i])!=0;}
        if(falseNegativeWords||(exact&&mismatches))throw std::runtime_error(std::string(names[mode])+" invalid output words="+std::to_string(mismatches));
        // Independent double geometry check on deterministic sampled rows.
        U64 cpuMismatch=0,checked=0,ambiguous=0;
        for(U64 p=0;p<h.m;p+=std::max<U64>(1,h.m/128)) {
            U64 nb=(offsets[p+1]-offsets[p])/32;
            for(unsigned row=0;row<64;row+=7)for(U64 j=0;j<offsets[p+1]-offsets[p];j++) {
                int ia=targets[p*64+row],ib=neighbors[offsets[p]+j];if(ia<0||ib<0)continue;
                double r2=0;for(int d=0;d<3;d++) {double delta=double((&xyz[ib].x)[d])-(&xyz[ia].x)[d];delta-=floor(delta/h.box[d]+.5)*h.box[d];r2+=delta*delta;}
                double c2=double(h.cutoff)*h.cutoff;if(fabs(r2-c2)<1.e-5*c2){ambiguous++;continue;}
                bool bit=(value[mo[p]+row*nb+j/32]>>(j%32))&1;cpuMismatch+=exact?bit!=(r2<c2):(!bit&&r2<c2);checked++;
            }
        }
        if(cpuMismatch)throw std::runtime_error("CPU sampled geometry mismatch");
        for(int i=0;i<warmup;i++)launch(mode);ck(cudaDeviceSynchronize());
        std::vector<float> times;
        for(int i=0;i<calls;i++){ck(cudaEventRecord(a));launch(mode);ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));float ms;ck(cudaEventElapsedTime(&ms,a,b));times.push_back(ms);}
        if(mode)result<<",";result<<"{\"name\":\""<<names[mode]<<"\",\"grid\":"<<(mode?h.m:nativeGrid)<<",\"block\":"<<(mode?512:256)
            <<",\"dynamic_shared\":"<<(mode?shared:0)<<",\"output_contract\":\""<<(exact?"exact-cutoff-mask":"conservative-prescreen-mask")
            <<"\",\"false_negative_words\":"<<falseNegativeWords<<",\"mismatch_words\":"<<mismatches<<",\"accepted_pairs\":"<<accepted
            <<",\"cpu_checked_pairs\":"<<checked<<",\"cpu_borderline_skipped\":"<<ambiguous<<",\"samples_ms\":[";
        for(int i=0;i<calls;i++){if(i)result<<",";result<<times[i];}std::sort(times.begin(),times.end());
        float median=calls%2?times[calls/2]:(times[calls/2-1]+times[calls/2])*.5f;
        result<<"],\"median_ms\":"<<median<<"}";result.flush();printf("%s %.6f ms accepted%llu\n",names[mode],median,(unsigned long long)accepted);fflush(stdout);
    }
    result<<"]}\n";result.close();
    cudaEventDestroy(a);cudaEventDestroy(b);cudaFree(dx);cudaFree(dt);cudaFree(od);cudaFree(dn);cudaFree(md);cudaFree(td);cudaFree(out);
    return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
