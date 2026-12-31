#pragma once
// Included within the caller's water namespace.
__device__ inline void consume(Scratch& s,unsigned packed) {
    unsigned pairs=packed&262143,records=packed>>18;
    if(records>maskSlots)asm volatile("trap;");
#if defined(FASTPO_BALANCED) && FASTPO_BALANCED
    // Assign each lane one contiguous interval. Pack the extra iterations
    // into consecutive warps so only one warp can have a partial tail.
    unsigned tid=threadIdx.x,q=pairs/threads,r=pairs%threads;
    unsigned begin=q*tid+min(tid,r),end=begin+q+(tid<r);
#else
    unsigned begin=pairs*threadIdx.x/threads,end=pairs*(threadIdx.x+1)/threads;
#endif
    if(begin==end)return;
    unsigned index=0;
    #pragma unroll
    for(unsigned step=entries/2;step;step>>=1){
        unsigned next=index+step;
#if defined(FASTPO_BALANCED) && FASTPO_BALANCED
        // Nonempty intervals imply records > 0. Clamp before reading
        // so every active lane can execute the same search step.
        next=min(next,records-1);
        if((s.masks[next].x>>14)<=begin)index=next;
#else
        if(next<records && (s.masks[next].x>>14)<=begin)index=next;
#endif
    }
    uint2 record=s.masks[index];
    unsigned mask=record.y,skip=begin-(record.x>>14);
#if defined(FASTPO_BALANCED) && FASTPO_BALANCED
    // __fns counts set bits starting at bit zero, with one-based rank.
    mask &= ~0u<<__fns(mask,0,skip+1);
#else
    while(skip){mask&=mask-1;--skip;}
#endif
    int a=record.x&1023;
    Row p=s.xyz[a];
    Force acc{};
    #pragma unroll 1
    for(unsigned i=begin;i<end;i++){
        if(!mask){
            record=s.masks[++index];
            mask=record.y;
            int next=record.x&1023;
            if(next!=a){
                acc.flush(s,a);a=next;p=s.xyz[a];acc=Force{};
            }
        }
        int j=((record.x>>10)&15)*32+__ffs(mask)-1;
        mask&=mask-1;
        contacts<false>(acc,p,s.xyz[j],s,j);
    }
    acc.flush(s,a);
}
