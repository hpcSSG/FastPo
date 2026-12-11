#pragma once
#include <cuda_runtime.h>

// Native cell gathering. The caller includes cupo_repro/screen.cuh first, for
// quantize/packHalf/halfUp/swizzle. No captured state is consumed here.
namespace piece_force {
__device__ __forceinline__ float divApprox(float a,float b) {
    float r; asm("div.approx.ftz.f32 %0,%1,%2;":"=f"(r):"f"(a),"f"(b));return r;
}
__device__ __forceinline__ int wrapCell(int i,int n) {
    return i<0?i+n:(i>=n?i-n:i);
}
// meta[14]: 0 supported, 1 inactive grid entry, 2 invalid dimensions,
// 3 general path requested/source overflow, 4 plane overflow.
// meta[54..60] cell starts; [61..63] spare. These survive force evaluation.
__device__ bool stageNative(float cutoff,const float* box,const float4* pos,
                           const float2* lj,const unsigned* cells,bool split,
                           int flags,unsigned* shared,unsigned* meta) {
    const int tid=threadIdx.x,lane=tid&31;
    if(tid<64)meta[tid]=0;
    __syncthreads();
    if(tid==0) {
        const float unit=divApprox(cutoff,1.f);
        int nx=__float2int_rz(__fdiv_rn(box[0],unit));
        int ny=__float2int_rz(__fdiv_rn(box[1],unit));
        int nz=__float2int_rz(__fdiv_rn(box[2],unit));
        if(nx<3||ny<3||nz<3)meta[14]=2;
        else {
            int xy=nx*ny,n=xy*nz,b=blockIdx.x;
            if(b>=n*(split?2:1))meta[14]=1;
            else {
                bool upper=split&&b>=n;int cell=b-(upper?n:0);
                float dx=divApprox(box[0],float(nx));
                float dy=divApprox(box[1],float(ny));
                float dz=divApprox(box[2],float(nz));
                float scale=__fdiv_rn(4095.f,__fmul_rn(3.f,fmaxf(dx,fmaxf(dy,dz))));
                meta[16]=__float_as_uint(dx);meta[17]=__float_as_uint(dy);meta[18]=__float_as_uint(dz);
                meta[19]=nx;meta[20]=ny;meta[21]=nz;
                meta[24]=meta[8]=__float_as_uint(scale);
                meta[25]=meta[9]=__float_as_uint(dx);
                meta[26]=meta[10]=__float_as_uint(dy);
                meta[27]=meta[11]=__float_as_uint(dz);
                float c=__fmaf_ru(scale,cutoff,__uint_as_float(0x3fde33d7));
                meta[28]=meta[12]=__float2int_rz(ceilf(__fmul_ru(c,c)))+2;
                meta[13]=__float_as_uint(cutoff);meta[6]=flags&2;
                int counts[7],starts[7];
                for(int k=0;k<7;k++) {
                    int index;
                    if(k<3)index=wrapCell(cell+(k-1)*xy,n);
                    else {
                        int q=k-3,ox=q<3?q-1:-1,oy=q<3?-1:0;
                        int x=wrapCell(cell%nx+ox,nx);
                        int y=wrapCell((cell/nx)%ny+oy,ny);
                        index=(cell/xy*ny+y)*nx+x;
                    }
                    starts[k]=cells[2*index];counts[k]=cells[2*index+1]-starts[k];
                    if(k<3&&split&&((!upper&&k==2)||(upper&&k!=2)))counts[k]=0;
                    meta[54+k]=starts[k];
                }
                meta[0]=counts[0]+counts[1]+counts[2];
                meta[2]=counts[0];meta[1]=counts[0]+counts[1];meta[3]=counts[1];
                meta[7]=counts[3]+counts[4]+counts[5]+counts[6];
                // Plane prefix offsets are retained in unused bg words.
                meta[22]=counts[3];meta[23]=counts[3]+counts[4];
                meta[29]=counts[3]+counts[4]+counts[5];
                if((flags&1)||meta[0]>352)meta[14]=3;
            }
        }
    }
    __syncthreads();
    if(meta[14])return false;
    float dx=__uint_as_float(meta[16]),dy=__uint_as_float(meta[17]),dz=__uint_as_float(meta[18]);
    float scale=__uint_as_float(meta[8]);
    if(tid<352) {
        int x=0,y=0,z=0,h=-16777216;bool q=false,e=false;
        if(tid<int(meta[0])) {
            int k=tid<int(meta[2])?0:(tid<int(meta[1])?1:2);
            int off=k==0?0:(k==1?meta[2]:meta[1]);
            int id=meta[54+k]+tid-off;float4 p=pos[id];
            p.z=__fmaf_rn(dz,float(k-1),p.z);
            reinterpret_cast<float4*>(shared)[tid]=p;
            reinterpret_cast<float2*>(shared+11776/4)[tid]=lj[id];
            shared[17664/4+tid]=id;
            float eps=__fmul_rn(dz,1.e-4f);
            if(p.z>__fsub_rn(-cutoff,eps)&&p.z<__fadd_rn(__fadd_rn(cutoff,dz),eps)) {
                x=quantize(p.x,dx,scale);y=quantize(p.y,dy,scale);z=quantize(p.z,dz,scale);
                h=-((x*x+y*y+z*z-int(meta[12]))>>1);
            }
            q=p.w!=0.f;e=lj[id].x!=0.f;
        }
        unsigned s=swizzle(tid);
        shared[29440/4+s]=packHalf(float(x),float(y));
        shared[29440/4+s+32]=packHalf(float(z),0.f)|(halfUp(__fmul_rn(float(h),1.f/2048))<<16);
        shared[20608/4+tid]=shared[23552/4+tid]=shared[26496/4+tid]=0;
        unsigned qm=__ballot_sync(~0u,q),em=__ballot_sync(~0u,e);
        if(lane==0){meta[32+tid/32]=qm;meta[43+tid/32]=em;}
    }
    // Each iteration visits a full warp, including inactive padding lanes.
    int rounded=(meta[7]+31)&~31;
    for(int i=tid;i<rounded;i+=512) {
        bool keep=false;int id=0;float4 p=make_float4(0,0,0,0);
        if(i<int(meta[7])) {
            int k=i<int(meta[22])?0:(i<int(meta[23])?1:(i<int(meta[29])?2:3));
            int off=k==0?0:(k==1?meta[22]:(k==2?meta[23]:meta[29]));
            id=meta[57+k]+i-off;p=pos[id];
            p.x=__fmaf_rn(dx,float(k<3?k-1:-1),p.x);
            p.y=__fmaf_rn(dy,float(k<3?-1:0),p.y);
            float ax=p.x<0?-p.x:(p.x>dx?__fsub_rn(p.x,dx):0.f);
            float ay=p.y<0?-p.y:(p.y>dy?__fsub_rn(p.y,dy):0.f);
            keep=__fmaf_rn(ax,ax,__fmul_rn(ay,ay))<__fmul_rn(cutoff,cutoff);
        }
        unsigned mask=__ballot_sync(~0u,keep);unsigned base=0;
        if(lane==0&&mask)base=atomicAdd(meta+4,__popc(mask));
        base=__shfl_sync(~0u,base,0);
        unsigned rank=base+__popc(mask&below(lane));
        if(keep&&rank<384) {
            int j=352+rank;
            reinterpret_cast<float4*>(shared)[j]=p;
            reinterpret_cast<float2*>(shared+11776/4)[j]=lj[id];
            shared[17664/4+j]=id;
            shared[20608/4+j]=shared[23552/4+j]=shared[26496/4+j]=0;
        }
    }
    __syncthreads();
    if(tid==0){meta[5]=meta[3]+meta[4];if(meta[4]>384)meta[14]=4;}
    __syncthreads();return meta[14]==0;
}
} // namespace piece_force
