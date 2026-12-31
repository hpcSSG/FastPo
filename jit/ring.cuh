// Each warp owns a tile of up to 32 targets and 32 source molecules.
// Target rows stay in registers. Rotate each source and its reaction force
// together, including inactive lanes, so ownership returns after 32 steps.
__device__ __forceinline__ void rotate3(float3& v,int next){
    v.x=__shfl_sync(~0u,v.x,next);
    v.y=__shfl_sync(~0u,v.y,next);
    v.z=__shfl_sync(~0u,v.z,next);
}
__device__ inline void consumeRing(Scratch& s,int nsrc){
    int lane=threadIdx.x&31, task=threadIdx.x/32;
    for(int group=0;group<cap/32;group++){
        int count=s.counts[group];
        int tiles=(count+31)/32;
        for(;task<tiles;task+=threads/32){
            int slot=task*32+lane;
            uint2 rec=slot<count?s.masks[group*total+slot]:make_uint2(0,0);
            int j=group*32+lane;
            Row a{},b{};
            if(rec.y)a=s.xyz[rec.x];
            if(j<nsrc)b=s.xyz[j];
            Force acc{},reaction{};
            int next=(lane+1)&31;
            #pragma unroll 1
            for(int step=0;step<32;step++){
                if(rec.y & (1u<<((lane+step)&31)))
                    contacts<false>(acc,a,b,reaction);
                b.m.x=__shfl_sync(~0u,b.m.x,next);
                b.m.y=__shfl_sync(~0u,b.m.y,next);
                b.m.z=__shfl_sync(~0u,b.m.z,next);
                #pragma unroll
                for(int k=1;k<sites;k++)rotate3(b.offset[k-1],next);
                #pragma unroll
                for(int k=0;k<sites;k++)rotate3(reaction.f[k],next);
            }
            if(rec.y)acc.flush(s,rec.x);
            if(j<nsrc)reaction.flush(s,j);
        }
        task-=tiles;
    }
}
