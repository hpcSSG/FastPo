// Independent reconstruction from documented algebra and observed layout.
// Vendor instruction bodies are not included.
#include <cuda_runtime.h>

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

template<bool Summary>
__global__ __launch_bounds__(512) void independentScreen(const unsigned* snapshots,unsigned* output) {
    extern __shared__ unsigned shared[];
    __shared__ __align__(16) unsigned metadata[64];
    const unsigned* row=snapshots+size_t(blockIdx.x)*8128;
    unsigned* out=output+size_t(blockIdx.x)*736*(Summary?4:22);
    if(!Summary)for(unsigned i=threadIdx.x;i<736*22;i+=512)out[i]=0;
    for(unsigned i=threadIdx.x;i<8064;i+=512)shared[i]=row[64+i];
    if(threadIdx.x>=16&&threadIdx.x<54)metadata[threadIdx.x]=row[threadIdx.x];
    __syncthreads();
    int count=row[5],center=row[3],centerStart=row[2],centerEnd=row[1];
    int maxChunks=(min(int(row[0]),352)+31)/32;
    for(int base=(threadIdx.x&~31);base<count;base+=512) {
        int target=base+(threadIdx.x&31);bool valid=target<count;
        int index=target<center?centerStart+target:352+target-center;
        unsigned tx=0,tz=0;float bias=__uint_as_float(0xcac00002);
        bool charge=false,lj=false;
        if(valid) {
            const float4 p=reinterpret_cast<const float4*>(shared)[index];
            int x=quantize(p.x,__uint_as_float(row[9]),__uint_as_float(row[8]));
            int y=quantize(p.y,__uint_as_float(row[10]),__uint_as_float(row[8]));
            int z=quantize(p.z,__uint_as_float(row[11]),__uint_as_float(row[8]));
            tx=packHalf(float(x),float(y));tz=packHalf(float(z),2048.f);
            bias=float(-((x*x+y*y+z*z)>>1)-1);
            charge=p.w!=0.f;lj=reinterpret_cast<const float*>(shared)[(11776+index*8)/4]!=0.f;
        }
        int centerChunks=max((centerEnd+31)/32,0);
        int chunks=(maxChunks>centerChunks&&base+32<=center)?centerChunks:maxChunks;
        unsigned rawCount=0,finalCount=0,rawHash=0,finalHash=0;
        #pragma unroll
        for(int j=0;j<11;j++) {
            unsigned raw=0,final=0;
            if(j<chunks) {
                raw=geometricMask(tx,tz,bias,shared+29440/4,j);
                if(!valid)raw=0;
                final=raw;
                if(row[6])final&=(charge?metadata[32+j]:0)|(lj?metadata[43+j]:0);
                if(target<center)final&=below(centerStart-32*j)|(~below(centerStart+target+1-32*j)&below(centerEnd-32*j));
            }
            rawCount+=__popc(raw);finalCount+=__popc(final);
            rawHash^=rot(raw,3*j);finalHash^=rot(final,3*j);
            if(!Summary&&target<736){out[target*22+j*2]=raw;out[target*22+j*2+1]=final;}
        }
        if(Summary&&target<736)reinterpret_cast<uint4*>(out)[target]=make_uint4(rawCount,finalCount,rawHash,finalHash);
    }
}

__global__ void independentSource(const unsigned* snapshots,unsigned* encoded) {
    const unsigned* row=snapshots+size_t(blockIdx.x)*8128;
    const float* data=reinterpret_cast<const float*>(row+64);
    unsigned* out=encoded+size_t(blockIdx.x)*704;
    int i=threadIdx.x;if(i>=352)return;
    int x=0,y=0,z=0,h=-16777216;
    if(i<int(row[0])) {
        float dz=__uint_as_float(row[18]),cutoff=__uint_as_float(row[13]);
        float zz=data[4*i+2],epsilon=__fmul_rn(dz,1.e-4f);
        bool rejected=!(zz>__fsub_rn(-cutoff,epsilon)&&zz<__fadd_rn(__fadd_rn(cutoff,dz),epsilon));
        if(!rejected) {
            x=quantize(data[4*i],__uint_as_float(row[9]),__uint_as_float(row[8]));
            y=quantize(data[4*i+1],__uint_as_float(row[10]),__uint_as_float(row[8]));
            z=quantize(zz,__uint_as_float(row[11]),__uint_as_float(row[8]));
            h=-((x*x+y*y+z*z-int(row[12]))>>1);
        }
    }
    unsigned index=swizzle(i);
    out[index]=packHalf(float(x),float(y));
    out[index+32]=packHalf(float(z),0.f)|(halfUp(__fmul_rn(float(h),1.f/2048))<<16);
}
