// Included inside namespace piece_force after the existing queue/math helpers.
// Independent count-controlled consumer inferred from native SASS dataflow.
template<bool LJ,bool Count>
struct StreamCursor {
    unsigned index,mask,chunk,loads,reloads;
    int target;
    float4 a;
    float2 sa;
    uint3 sum;

    __device__ __forceinline__ void load(unsigned* shared,const uint2* queue) {
        uint2 item=record(queue,index,LJ);
        mask=item.y;chunk=(item.x>>10)&15;
        int next=item.x&1023;
        if constexpr(Count) loads++;
        if(next!=target) {
            if(target>=0) sharedAdd(shared,target,sum);
            target=next;sum=make_uint3(0,0,0);
            a=reinterpret_cast<const float4*>(shared)[target];
            if constexpr(LJ) sa=reinterpret_cast<const float2*>(shared+11776/4)[target];
            if constexpr(Count) reloads++;
        }
    }

    __device__ __forceinline__ unsigned step(unsigned* shared,const uint2* queue,Split split) {
        if(!mask) {index++;load(shared,queue);}
        unsigned b=chunk*32+__ffs(mask)-1;
        mask &= mask-1;
        PairDelta value=evaluateLoaded<LJ>(a,sa,shared,b,split);
        if(value.active) {
            sum.x+=unsigned(value.x);sum.y+=unsigned(value.y);sum.z+=unsigned(value.z);
            sharedAdd(shared,b,make_uint3(unsigned(value.x),unsigned(value.y),unsigned(value.z)),true);
        }
        if constexpr(Count) return value.active;
        else return 0;
    }
};

template<bool LJ,int Unroll,bool Count>
__device__ __forceinline__ unsigned consumeStream(unsigned* shared,const uint2* queue,
        Split split,unsigned begin,unsigned end,unsigned records) {
    if(begin>=end) return 0;
    StreamCursor<LJ,Count> cursor;
    cursor.index=0;cursor.target=-1;cursor.loads=cursor.reloads=0;
    cursor.sa=make_float2(0,0);
    #pragma unroll
    for(unsigned step=1024;step;step>>=1) {
        unsigned candidate=cursor.index+step;
        if(candidate<records && (record(queue,candidate,LJ).x>>14)<=begin) cursor.index=candidate;
    }
    unsigned firstPrefix=record(queue,cursor.index,LJ).x>>14;
    cursor.load(shared,queue);
    cursor.mask=skipPrefix(cursor.mask,begin-firstPrefix);
    unsigned count=end-begin,passed=0;
    if constexpr(Unroll==2) {
        unsigned even=count&~1u;
        #pragma unroll 1
        for(unsigned n=0;n<even;n+=2) {
            passed+=cursor.step(shared,queue,split);
            passed+=cursor.step(shared,queue,split);
        }
        if(count&1) passed+=cursor.step(shared,queue,split);
    } else {
        #pragma unroll 1
        for(unsigned n=0;n<count;n++) passed+=cursor.step(shared,queue,split);
    }
    sharedAdd(shared,cursor.target,cursor.sum);
    if constexpr(Count) {
        atomicAdd(fastpo_counts+14,1ull);
        atomicAdd(fastpo_counts+15,(unsigned long long)cursor.loads);
        atomicAdd(fastpo_counts+16,(unsigned long long)cursor.reloads);
        atomicAdd(fastpo_counts+17,(unsigned long long)count);
        if constexpr(Unroll==2) {
            atomicAdd(fastpo_counts+18,(unsigned long long)(count/2));
            atomicAdd(fastpo_counts+19,(unsigned long long)(count&1));
        }
    }
    return passed;
}

template<bool LJ,int Unroll>
__device__ __forceinline__ unsigned streamDispatch(unsigned* shared,const uint2* queue,
        Split split,unsigned begin,unsigned end,unsigned records,bool debug) {
    if(debug) return consumeStream<LJ,Unroll,true>(shared,queue,split,begin,end,records);
    return consumeStream<LJ,Unroll,false>(shared,queue,split,begin,end,records);
}
