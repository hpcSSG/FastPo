#pragma once
// Shared by native and NVRTC piece kernels.
__device__ __forceinline__ unsigned packHalf(float x,float y) {
    unsigned r;asm("{.reg .b16 a,b;cvt.rn.f16.f32 a,%1;cvt.rn.f16.f32 b,%2;mov.b32 %0,{a,b};}":"=r"(r):"f"(x),"f"(y));return r;
}
__device__ __forceinline__ unsigned halfUp(float x) {
    unsigned r;asm("{.reg .b16 h;cvt.rp.f16.f32 h,%1;cvt.u32.u16 %0,h;}":"=r"(r):"f"(x));return r;
}
__device__ __forceinline__ int quantize(float x,float shift,float scale) {
    float f=__fmul_rn(__fadd_rn(x,shift),scale);
    return __float2int_rn(fminf(4095.f,fmaxf(0.f,f)))-2048;
}
__device__ __forceinline__ unsigned swizzle(unsigned i) {
    return 64*(i/32)+(i&16)+8*(i&1)+((i>>1)&7);
}
__device__ __forceinline__ unsigned below(int n) {
    return n<=0?0:n>=32?0xffffffffu:(1u<<n)-1;
}
__device__ __forceinline__ unsigned rot(unsigned x,unsigned n) {
    return (x<<n)|(x>>((32-n)&31));
}
__device__ __forceinline__ unsigned geometricMask(unsigned tx,unsigned tz,float bias,
                                                  const unsigned* source,int chunk) {
    unsigned lane=threadIdx.x&31,g=lane>>2,part=lane&3;
    unsigned row=g+16*(part>>1);
    unsigned x0=__shfl_sync(~0u,tx,row),z0=__shfl_sync(~0u,tz,row);
    unsigned x1=__shfl_sync(~0u,tx,row+8),z1=__shfl_sync(~0u,tz,row+8);
    unsigned a=(part&1)?z0:x0,b=(part&1)?z1:x1;
    float c0=__shfl_sync(~0u,bias,row),c1=__shfl_sync(~0u,bias,row+8);
    unsigned lo=0,hi=0;
    #pragma unroll
    for(unsigned j=0;j<8;j++) {
        unsigned idx=swizzle(chunk*32+16*((g&3)>>1)+2*(7-j)+(g&1));
        unsigned feature=source[idx+((part&1)?32:0)];
        if((part>>1)!=(g>>2))feature=0;
        float d0,d1,d2,d3;
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%8,%8};"
            :"=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3):"r"(a),"r"(b),"r"(feature),"f"(c0),"f"(c1));
        lo=(lo<<1)|(__float_as_uint(d1)>>31);lo=(lo<<1)|(__float_as_uint(d0)>>31);
        hi=(hi<<1)|(__float_as_uint(d3)>>31);hi=(hi<<1)|(__float_as_uint(d2)>>31);
    }
    unsigned combined=lo|(hi<<16),from=4*(lane&7)+2*(lane>>4);
    unsigned u=__shfl_sync(~0u,combined,from),v=__shfl_sync(~0u,combined,from+1);
    return ~((lane&8)?(u>>16)|(v&0xffff0000u):(u&0xffffu)|(v<<16));
}
