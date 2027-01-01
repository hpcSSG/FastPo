// Independent reconstruction from documented algebra and observed layout.
// Vendor instruction bodies are not included.
#include <cuda_runtime.h>

#include "hmma.cuh"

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
