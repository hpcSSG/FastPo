// Independent native ABI replacement: gather -> HMMA -> compact queue ->
// balanced pair workers -> modular shared32/global32 gradients. No snapshots.
#include "../cupo_repro/screen.cuh"
#include "staging.cuh"
#include "pair_math.cuh"
#ifndef FASTPO_QUEUE_CURSOR
#define FASTPO_QUEUE_CURSOR 3
#endif
#ifndef FASTPO_QUEUE_LIMIT
#define FASTPO_QUEUE_LIMIT 2048
#endif
#ifndef FASTPO_SKIP_EMPTY_RESERVATIONS
#define FASTPO_SKIP_EMPTY_RESERVATIONS 0
#endif
#ifndef FASTPO_WARP_CLASS_DISPATCH
#define FASTPO_WARP_CLASS_DISPATCH 0
#endif
#ifndef FASTPO_PIPELINED_RESERVATIONS
#define FASTPO_PIPELINED_RESERVATIONS 0
#endif
static_assert(FASTPO_QUEUE_LIMIT>0&&FASTPO_QUEUE_LIMIT<=2048,"queue capacity");
extern "C" {
__device__ unsigned long long fastpo_counts[32];
__device__ int fastpo_debug_enabled=1;
}
namespace piece_force {
struct Split {float cutoff,alpha;};
__device__ __forceinline__ unsigned warpSum(unsigned x) {
    #pragma unroll
    for(int shift=16;shift;shift>>=1)x+=__shfl_down_sync(~0u,x,shift);
    return __shfl_sync(~0u,x,0);
}
__device__ __forceinline__ unsigned scan(unsigned x) {
    unsigned lane=threadIdx.x&31;
    #pragma unroll
    for(int shift=1;shift<32;shift<<=1){unsigned y=__shfl_up_sync(~0u,x,shift);if(lane>=unsigned(shift))x+=y;}
    return x;
}
__device__ __forceinline__ unsigned makeMasks(const unsigned* shared,const unsigned* meta,
 int base,unsigned (&masks)[11],int& physical,bool& hasLJ) {
    int target=base+(threadIdx.x&31),center=meta[3];bool valid=target<int(meta[5]);
    physical=target<center?int(meta[2])+target:352+target-center;
    unsigned tx=0,tz=0;float bias=__uint_as_float(0xcac00002);bool charge=false;
    hasLJ=false;
    if(valid){
        float4 p=reinterpret_cast<const float4*>(shared)[physical];
        int x=quantize(p.x,__uint_as_float(meta[9]),__uint_as_float(meta[8]));
        int y=quantize(p.y,__uint_as_float(meta[10]),__uint_as_float(meta[8]));
        int z=quantize(p.z,__uint_as_float(meta[11]),__uint_as_float(meta[8]));
        tx=packHalf(float(x),float(y));tz=packHalf(float(z),2048.f);
        bias=float(-((x*x+y*y+z*z)>>1)-1);charge=p.w!=0.f;
        hasLJ=(shared[(11776+8*physical)/4]&0x7fffffffu)!=0;
    }
    int maxChunks=(min(int(meta[0]),352)+31)/32,centerChunks=max((int(meta[1])+31)/32,0);
    int chunks=(maxChunks>centerChunks&&base+32<=center)?centerChunks:maxChunks;
    unsigned rawCount=0;
    #pragma unroll
    for(int j=0;j<11;j++){
        unsigned mask=0;
        if(j<chunks){
            mask=geometricMask(tx,tz,bias,shared+29440/4,j);if(!valid)mask=0;
            rawCount+=__popc(mask);
            if(meta[6])mask&=(charge?meta[32+j]:0)|(hasLJ?meta[43+j]:0);
            if(target<center)mask&=below(int(meta[2])-32*j)|(~below(int(meta[2])+target+1-32*j)&below(int(meta[1])-32*j));
        }
        masks[j]=mask;
    }
    return rawCount;
}
__device__ __forceinline__ void sharedAdd(unsigned* shared,int atom,uint3 f,bool negative=false){
    if(negative){f.x=0u-f.x;f.y=0u-f.y;f.z=0u-f.z;}
    atomicAdd(shared+20608/4+atom,f.x);atomicAdd(shared+23552/4+atom,f.y);atomicAdd(shared+26496/4+atom,f.z);
}
template<bool LJ>
__device__ __forceinline__ PairDelta evaluate(const unsigned* shared,int a,int b,Split split){
    float2 sa=make_float2(0,0),sb=sa;
    if constexpr(LJ){sa=reinterpret_cast<const float2*>(shared+11776/4)[a];sb=reinterpret_cast<const float2*>(shared+11776/4)[b];}
    return native_pair_delta<LJ>(reinterpret_cast<const float4*>(shared)[a],sa,
                                reinterpret_cast<const float4*>(shared)[b],sb,split.cutoff*split.cutoff,split.alpha);
}
template<bool LJ>
__device__ __forceinline__ PairDelta evaluateLoaded(float4 a,float2 sa,const unsigned* shared,int b,Split split){
    float2 sb=make_float2(0,0);
    if constexpr(LJ)sb=reinterpret_cast<const float2*>(shared+11776/4)[b];
    return native_pair_delta<LJ>(a,sa,reinterpret_cast<const float4*>(shared)[b],sb,split.cutoff*split.cutoff,split.alpha);
}
__device__ __forceinline__ uint2 record(const uint2* queue,unsigned index,bool lj){return queue[lj?2047-index:index];}
__device__ __forceinline__ unsigned skipPrefix(unsigned mask,unsigned rank){
    if(!rank)return mask;
    unsigned bits=mask,index=0;
    #pragma unroll
    for(int step=16;step;step>>=1){
        unsigned low=below(step),count=__popc(bits&low);bool upper=rank>=count;
        rank-=upper?count:0;index+=upper?step:0;bits=upper?bits>>step:bits&low;
    }
    return mask&(~0u<<index);
}
template<bool LJ>
__device__ __forceinline__ unsigned consumeClass(unsigned* shared,const uint2* queue,
 Split split,unsigned begin,unsigned end,unsigned count){
    if(begin>=end)return 0;
    unsigned recordIndex=0;
    #pragma unroll
    for(unsigned step=1024;step;step>>=1){
        unsigned candidate=recordIndex+step;
        if(candidate<count&&(record(queue,candidate,LJ).x>>14)<=begin)recordIndex=candidate;
    }
    unsigned pos=begin,passed=0;int previous=-1;uint3 sum=make_uint3(0,0,0);
    float4 a=make_float4(0,0,0,0);float2 sa=make_float2(0,0);
    while(pos<end){
        uint2 item=record(queue,recordIndex,LJ);unsigned mask=skipPrefix(item.y,pos-(item.x>>14));
        int physical=item.x&1023,chunk=(item.x>>10)&15;
        if(previous!=physical){
            if(previous>=0)sharedAdd(shared,previous,sum);
            previous=physical;sum=make_uint3(0,0,0);
            a=reinterpret_cast<const float4*>(shared)[physical];
            if constexpr(LJ)sa=reinterpret_cast<const float2*>(shared+11776/4)[physical];
        }
        while(mask&&pos<end){
            int b=chunk*32+__ffs(mask)-1;mask&=mask-1;pos++;
            PairDelta f=evaluateLoaded<LJ>(a,sa,shared,b,split);
            if(f.active){
                passed++;sum.x+=unsigned(f.x);sum.y+=unsigned(f.y);sum.z+=unsigned(f.z);
                sharedAdd(shared,b,make_uint3(unsigned(f.x),unsigned(f.y),unsigned(f.z)),true);
            }
        }
        recordIndex++;
    }
    if(previous>=0)sharedAdd(shared,previous,sum);
    return passed;
}
#include "worker_stream.cuh"
}
extern "C" __global__ __launch_bounds__(512) void fastpo_piece_force(
 int stride,const float* box,const float4* positions,const float2* parameters,
 piece_force::Split split,const unsigned* cells,unsigned* force,bool halfSplit,int flags){
    using namespace piece_force;
    extern __shared__ unsigned shared[];
    __shared__ unsigned meta[64],state[5]; // class reserves,total packed,raw count,debug full-zero packed
    bool debug=fastpo_debug_enabled!=0;
    if(threadIdx.x==0&&debug)atomicAdd(fastpo_counts,1ull);
    if(!stageNative(split.cutoff,box,positions,parameters,cells,halfSplit,flags,shared,meta)){
        if(threadIdx.x==0){if(meta[14]==1){if(debug)atomicAdd(fastpo_counts+10,1ull);}else{atomicAdd(fastpo_counts+1,1ull);atomicOr(fastpo_counts+11,1ull<<meta[14]);}}
        return;
    }
    if(threadIdx.x<5)state[threadIdx.x]=0;
    __syncthreads();
    uint2* queue=reinterpret_cast<uint2*>(shared+32256/4);
    unsigned lane=threadIdx.x&31;
    // Legacy mode uses CTA-wide capacity checks. Pipeline mode atomically
    // reserves total capacity first, allowing independent warp progress.
#if FASTPO_PIPELINED_RESERVATIONS
    for(int base=(threadIdx.x&~31);base<int(meta[5]);base+=512){
#else
    for(int batch=0;batch<int(meta[5]);batch+=512){
        int base=batch+(threadIdx.x&~31);
#endif
        unsigned masks[11],pairs=0,records=0;int physical;bool lj;
        unsigned raw=0;physical=0;lj=false;
        if(base<int(meta[5]))raw=makeMasks(shared,meta,base,masks,physical,lj);
        else {
            #pragma unroll
            for(int j=0;j<11;j++)masks[j]=0;
        }
        #pragma unroll
        for(int j=0;j<11;j++){pairs+=__popc(masks[j]);records+=masks[j]!=0;}
        unsigned packed=pairs+(records<<18);
        unsigned z=lj?0:packed,l=lj?packed:0,zScan=scan(z),lScan=scan(l);
        unsigned zTotal=__shfl_sync(~0u,zScan,31),lTotal=__shfl_sync(~0u,lScan,31);
        unsigned zBase=0,lBase=0,warpAccepted=1;
        unsigned rawSum=debug?warpSum(raw):0;
        if(lane==0){
#if FASTPO_PIPELINED_RESERVATIONS
            unsigned combined=zTotal+lTotal;
            if(combined) {
                unsigned previous=atomicAdd(state+2,combined);
                warpAccepted=((previous+combined)>>18)<=FASTPO_QUEUE_LIMIT;
            }
            if(debug && zTotal) atomicAdd(state+4,zTotal);
            if(warpAccepted) {
#endif
#if FASTPO_SKIP_EMPTY_RESERVATIONS
            if(zTotal) zBase=atomicAdd(state,zTotal);
            else if(debug) atomicAdd(fastpo_counts+12,1ull);
            if(lTotal) lBase=atomicAdd(state+1,lTotal);
            else if(debug) atomicAdd(fastpo_counts+13,1ull);
#else
            zBase=atomicAdd(state,zTotal);lBase=atomicAdd(state+1,lTotal);
#endif
#if FASTPO_PIPELINED_RESERVATIONS
            }
#endif
            if(debug)atomicAdd(state+3,rawSum);
        }
        zBase=__shfl_sync(~0u,zBase,0);lBase=__shfl_sync(~0u,lBase,0);
        unsigned prefix=(lj?lBase+lScan-l:zBase+zScan-z),pairPrefix=prefix&262143,recordPrefix=prefix>>18;
#if FASTPO_PIPELINED_RESERVATIONS
        bool capacity=__shfl_sync(~0u,warpAccepted,0)!=0;
#else
        __syncthreads();
        bool capacity=((state[0]>>18)+(state[1]>>18))<=FASTPO_QUEUE_LIMIT;
#endif
        #pragma unroll
        for(int j=0;j<11;j++)if(capacity&&masks[j]){
            unsigned slot=lj?2047-recordPrefix:recordPrefix;
            if(recordPrefix<2048)queue[slot]=make_uint2((pairPrefix<<14)|(j<<10)|physical,masks[j]);
            pairPrefix+=__popc(masks[j]);recordPrefix++;
        }
#if !FASTPO_PIPELINED_RESERVATIONS
        __syncthreads();
#endif
    }
    __syncthreads();
    unsigned zeroPairs=state[0]&262143,ljPairs=state[1]&262143;
    unsigned zeroRecords=state[0]>>18,ljRecords=state[1]>>18;
#if FASTPO_PIPELINED_RESERVATIONS
    unsigned totalPairs=state[2]&262143,totalRecords=state[2]>>18;
#else
    unsigned totalPairs=zeroPairs+ljPairs,totalRecords=zeroRecords+ljRecords;
#endif
    bool overflow=totalRecords>FASTPO_QUEUE_LIMIT;
    if(threadIdx.x==0&&debug){
        atomicAdd(fastpo_counts+2,static_cast<unsigned long long>(overflow));
        atomicAdd(fastpo_counts+3,static_cast<unsigned long long>(state[3]));
        atomicAdd(fastpo_counts+4,static_cast<unsigned long long>(totalPairs));
        atomicAdd(fastpo_counts+6,static_cast<unsigned long long>(totalRecords));
#if FASTPO_PIPELINED_RESERVATIONS
        atomicAdd(fastpo_counts+7,static_cast<unsigned long long>(state[4]&262143));
        atomicAdd(fastpo_counts+8,static_cast<unsigned long long>((state[2]-state[4])&262143));
#else
        atomicAdd(fastpo_counts+7,static_cast<unsigned long long>(zeroPairs));
        atomicAdd(fastpo_counts+8,static_cast<unsigned long long>(ljPairs));
#endif
        atomicMax(fastpo_counts+9,static_cast<unsigned long long>(totalRecords));
    }
    unsigned passed=0;
    if(overflow){
        for(int base=(threadIdx.x&~31);base<int(meta[5]);base+=512){
            unsigned masks[11];int physical;bool lj;makeMasks(shared,meta,base,masks,physical,lj);
            uint3 sum=make_uint3(0,0,0);
            #pragma unroll 1
            for(int j=0;j<11;j++)while(masks[j]){
                int b=32*j+__ffs(masks[j])-1;masks[j]&=masks[j]-1;
                PairDelta f=lj?evaluate<true>(shared,physical,b,split):evaluate<false>(shared,physical,b,split);
                passed+=f.active;sum.x+=unsigned(f.x);sum.y+=unsigned(f.y);sum.z+=unsigned(f.z);
                sharedAdd(shared,b,make_uint3(unsigned(f.x),unsigned(f.y),unsigned(f.z)),true);
            }
            if(base+int(lane)<int(meta[5]))sharedAdd(shared,physical,sum);
        }
    }else{
        unsigned begin=(totalPairs*threadIdx.x)/512,end=(totalPairs*(threadIdx.x+1))/512;
#if FASTPO_QUEUE_CURSOR >= 3
        constexpr int Unroll=FASTPO_QUEUE_CURSOR==4?2:1;
#if FASTPO_WARP_CLASS_DISPATCH
        unsigned warpFirst=threadIdx.x&~31u;
        unsigned warpBegin=(totalPairs*warpFirst)>>9,warpEnd=(totalPairs*(warpFirst+32))>>9;
        if(warpEnd<=zeroPairs) {
            if(debug && lane==0) atomicAdd(fastpo_counts+20,1ull);
            passed+=streamDispatch<false,Unroll>(shared,queue,split,begin,end,zeroRecords,debug);
        } else if(warpBegin>=zeroPairs) {
            if(debug && lane==0) atomicAdd(fastpo_counts+21,1ull);
            passed+=streamDispatch<true,Unroll>(shared,queue,split,begin-zeroPairs,end-zeroPairs,ljRecords,debug);
        } else {
            if(debug && lane==0) atomicAdd(fastpo_counts+22,1ull);
#endif
            if(begin<zeroPairs) passed+=streamDispatch<false,Unroll>(shared,queue,split,begin,min(end,zeroPairs),zeroRecords,debug);
            if(end>zeroPairs) passed+=streamDispatch<true,Unroll>(shared,queue,split,max(begin,zeroPairs)-zeroPairs,end-zeroPairs,ljRecords,debug);
#if FASTPO_WARP_CLASS_DISPATCH
        }
#endif
#elif FASTPO_QUEUE_CURSOR == 2
        if(begin<zeroPairs)passed+=consumeClass<false>(shared,queue,split,begin,min(end,zeroPairs),zeroRecords);
        if(end>zeroPairs)passed+=consumeClass<true>(shared,queue,split,max(begin,zeroPairs)-zeroPairs,end-zeroPairs,ljRecords);
#else
        unsigned pos=begin;
        int previous=-1;uint3 sum=make_uint3(0,0,0);
#if FASTPO_QUEUE_CURSOR == 1
        float4 cachedPosition=make_float4(0,0,0,0);float2 cachedParameters=make_float2(0,0);
        while(pos<end){
            bool lj=pos>=zeroPairs;unsigned ordinal=lj?pos-zeroPairs:pos;
            unsigned classEnd=lj?end:min(end,zeroPairs),lo=0,hi=lj?ljRecords:zeroRecords;
            while(lo+1<hi){unsigned middle=(lo+hi)/2;if((record(queue,middle,lj).x>>14)<=ordinal)lo=middle;else hi=middle;}
            while(pos<classEnd){
                uint2 item=record(queue,lo,lj);unsigned mask=item.y,skip=ordinal-(item.x>>14);
                while(skip--&&mask)mask&=mask-1;
                int physical=item.x&1023,chunk=(item.x>>10)&15;
                if(previous!=physical){
                    if(previous>=0)sharedAdd(shared,previous,sum);
                    sum=make_uint3(0,0,0);previous=physical;
                    cachedPosition=reinterpret_cast<const float4*>(shared)[physical];
                    if(lj)cachedParameters=reinterpret_cast<const float2*>(shared+11776/4)[physical];
                }
                while(mask&&pos<classEnd){
                    int b=chunk*32+__ffs(mask)-1;mask&=mask-1;pos++;ordinal++;
                    PairDelta f=lj?evaluateLoaded<true>(cachedPosition,cachedParameters,shared,b,split):evaluateLoaded<false>(cachedPosition,cachedParameters,shared,b,split);
                    passed+=f.active;sum.x+=unsigned(f.x);sum.y+=unsigned(f.y);sum.z+=unsigned(f.z);
                    sharedAdd(shared,b,make_uint3(unsigned(f.x),unsigned(f.y),unsigned(f.z)),true);
                }
                lo++;
            }
        }
#else
        while(pos<end){
            bool lj=pos>=zeroPairs;unsigned ordinal=lj?pos-zeroPairs:pos;
            unsigned lo=0,hi=lj?ljRecords:zeroRecords;
            while(lo+1<hi){unsigned middle=(lo+hi)/2;if((record(queue,middle,lj).x>>14)<=ordinal)lo=middle;else hi=middle;}
            uint2 item=record(queue,lo,lj);unsigned mask=item.y,skip=ordinal-(item.x>>14);
            while(skip--&&mask)mask&=mask-1;
            int physical=item.x&1023,chunk=(item.x>>10)&15;
            if(previous!=physical){if(previous>=0)sharedAdd(shared,previous,sum);sum=make_uint3(0,0,0);previous=physical;}
            while(mask&&pos<end){
                int b=chunk*32+__ffs(mask)-1;mask&=mask-1;pos++;
                PairDelta f=lj?evaluate<true>(shared,physical,b,split):evaluate<false>(shared,physical,b,split);
                passed+=f.active;sum.x+=unsigned(f.x);sum.y+=unsigned(f.y);sum.z+=unsigned(f.z);
                sharedAdd(shared,b,make_uint3(unsigned(f.x),unsigned(f.y),unsigned(f.z)),true);
            }
        }
#endif
        if(previous>=0)sharedAdd(shared,previous,sum);
#endif
    }
    if(debug){unsigned sum=warpSum(passed);if(lane==0)atomicAdd(fastpo_counts+5,static_cast<unsigned long long>(sum));}
    __syncthreads();
    for(int i=threadIdx.x;i<int(meta[4])+352;i+=512){
        if(i<352&&i>=int(meta[0]))continue;
        unsigned id=shared[17664/4+i];
        atomicAdd(force+id,shared[20608/4+i]);atomicAdd(force+stride+id,shared[23552/4+i]);atomicAdd(force+2*stride+id,shared[26496/4+i]);
    }
}
