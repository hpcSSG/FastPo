// Original conservative warp-local filter. Coordinates are cutoff-normalized.
// No vendor code; m16n8k8 fragment mapping follows NVIDIA's PTX ISA.
__device__ __forceinline__ unsigned fastpoHalf2(float lo,float hi) {
    unsigned packed;
    asm("{ .reg .b16 l,h; cvt.rn.f16.f32 l,%1; cvt.rn.f16.f32 h,%2; mov.b32 %0,{l,h}; }"
        : "=r"(packed):"f"(lo),"f"(hi));
    return packed;
}
__device__ __forceinline__ unsigned fastpoQuartetOr(unsigned x) {
    x |= __shfl_xor_sync(0xffffffffu,x,1);
    x |= __shfl_xor_sync(0xffffffffu,x,2);
    return x;
}
__device__ __forceinline__ unsigned fastpoScreenMask(float4 a,float4 b,int lane,int mode) {
    bool safe=fabsf(a.x)<=4.f&&fabsf(a.y)<=4.f&&fabsf(a.z)<=4.f&&
              fabsf(b.x)<=4.f&&fabsf(b.y)<=4.f&&fabsf(b.z)<=4.f;
    if(!__all_sync(0xffffffffu,safe)) return 0xffffffffu;
    if(mode==1) {
        unsigned mask=0;
        for(int j=0;j<32;j++) {
            float dx=a.x-__shfl_sync(0xffffffffu,b.x,j);
            float dy=a.y-__shfl_sync(0xffffffffu,b.y,j);
            float dz=a.z-__shfl_sync(0xffffffffu,b.z,j);
            if(!(dx*dx+dy*dy+dz*dz>1.25f)) mask|=1u<<j;
        }
        return mask;
    }
    const int g=lane>>2,t=lane&3;
    const float an=a.x*a.x+a.y*a.y+a.z*a.z;
    const float bn=b.x*b.x+b.y*b.y+b.z*b.z;
    unsigned mask=0;
    #pragma unroll
    for(int rowBase=0;rowBase<32;rowBase+=16) {
        float ax=__shfl_sync(0xffffffffu,a.x,rowBase+g),ay=__shfl_sync(0xffffffffu,a.y,rowBase+g),az=__shfl_sync(0xffffffffu,a.z,rowBase+g);
        float cx=__shfl_sync(0xffffffffu,a.x,rowBase+g+8),cy=__shfl_sync(0xffffffffu,a.y,rowBase+g+8),cz=__shfl_sync(0xffffffffu,a.z,rowBase+g+8);
        unsigned ar0=fastpoHalf2(t==0?ax:t==1?az:0.f,t==0?ay:0.f);
        unsigned ar1=fastpoHalf2(t==0?cx:t==1?cz:0.f,t==0?cy:0.f);
        float na0=__shfl_sync(0xffffffffu,an,rowBase+g),na1=__shfl_sync(0xffffffffu,an,rowBase+g+8);
        #pragma unroll
        for(int colBase=0;colBase<32;colBase+=8) {
            float bx=__shfl_sync(0xffffffffu,b.x,colBase+g),by=__shfl_sync(0xffffffffu,b.y,colBase+g),bz=__shfl_sync(0xffffffffu,b.z,colBase+g);
            unsigned br=fastpoHalf2(t==0?bx:t==1?bz:0.f,t==0?by:0.f);
            float d0,d1,d2,d3;
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
                :"=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3):"r"(ar0),"r"(ar1),"r"(br),"f"(0.f));
            float nb0=__shfl_sync(0xffffffffu,bn,colBase+2*t),nb1=__shfl_sync(0xffffffffu,bn,colBase+2*t+1);
            unsigned lo=unsigned(!(na0+nb0-2.f*d0>1.25f)) | (unsigned(!(na0+nb1-2.f*d1>1.25f))<<1);
            unsigned hi=unsigned(!(na1+nb0-2.f*d2>1.25f)) | (unsigned(!(na1+nb1-2.f*d3>1.25f))<<1);
            lo=fastpoQuartetOr(lo<<(2*t));hi=fastpoQuartetOr(hi<<(2*t));
            unsigned mine0=__shfl_sync(0xffffffffu,lo,4*(lane&7));
            unsigned mine1=__shfl_sync(0xffffffffu,hi,4*(lane&7));
            if(lane>=rowBase&&lane<rowBase+16) mask|=((lane&8)?mine1:mine0)<<colBase;
        }
    }
    return mask;
}
