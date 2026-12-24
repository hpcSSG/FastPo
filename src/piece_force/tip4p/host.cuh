#pragma once
#include "queue/kernel.cuh"
#include "water.cuh"
#include <stdexcept>
#include <cmath>
namespace piece_force::tip4p {
__global__ void fastpo_bin(int n,const float3* coords,const float* box,int3 dims,float4* p,unsigned* ranges,int capacity){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float3 x=coords[i];
    auto axis=[](float& a,float L,int dim){
        float t=fmaf(-floorf(a/L),L,a);
        float dx=L/dim;
        int c=max(0,min(dim-1,int(t/dx)));
        a=fmaf(-float(c),dx,t);
        return c;
    };
    x.x=fmaf(-floorf(x.y/box[1]),box[3],x.x);
    int ix=axis(x.x,box[0],dims.x),iy=axis(x.y,box[1],dims.y),iz=axis(x.z,box[2],dims.z);
    int cell=(iz*dims.y+iy)*dims.x+ix;
    unsigned active=__activemask();
    unsigned peers=__match_any_sync(active,cell);
    unsigned lane=threadIdx.x%32,leader=__ffs(peers)-1,base=0;
    if(leader==lane)base=atomicAdd(ranges+2*cell+1,__popc(peers));
    unsigned idx=__shfl_sync(active,base,leader)+__popc(peers&((1u<<lane)-1));
    if(idx>=capacity*(cell+1)){asm volatile("trap;");return;}
    p[idx]=make_float4(x.x,x.y,x.z,float(i));
}
__global__ void fastpo_ranges(int n,unsigned* ranges,int cap){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) reinterpret_cast<uint2*>(ranges)[i]=make_uint2(i*cap,i*cap);
}
__global__ void fastpo_add(int n,const int* src,unsigned long long* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        int v=src[i];if(v>2000000000||v< -2000000000)asm volatile("trap;");
        atomicAdd(dst+i,static_cast<unsigned long long>(static_cast<long long>(v)*65536ll));
    }
}
// One workspace per group, on the same device and stream as the caller.
// Q coordinates are consecutive H,H,M triples. Oxygen uses a separate call.
class Workspace {
    using U=unsigned long long;
    static void check(cudaError_t status){
        if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    }
    int n=0,capacity=0;
    bool grouped=false,charges=false;
    unsigned *cells=nullptr,*force=nullptr;
    void* xyz=nullptr;
    static constexpr int maxCells=10000;
public:
    Workspace()=default;
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
    ~Workspace(){cudaFree(force);cudaFree(cells);cudaFree(xyz);}

    // useMolecules=false retains the atom-wise queue for reference checks.
    void setup(int sz,bool isQ,bool useMolecules=true){
        if(n || sz<=0 || sz>3*(1<<22) || (isQ && sz%3))
            throw std::invalid_argument("invalid TIP4P group or repeated setup");
        n=sz;charges=isQ;grouped=charges&&useMolecules;
        capacity=grouped?water::cap:(charges?352:112);
        size_t bytes=grouped?sizeof(water::Row):sizeof(float4);
        check(cudaMalloc(&xyz,maxCells*capacity*bytes));
        check(cudaMalloc(&cells,2*maxCells*sizeof(unsigned)));
        check(cudaMalloc(&force,3*n*sizeof(unsigned)));
        if(grouped)
            check(cudaFuncSetAttribute(water::fastpo_piece_force_water,
                  cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(water::Scratch)));
        else
            check(cudaFuncSetAttribute(fastpo_piece_force,
                  cudaFuncAttributeMaxDynamicSharedMemorySize,pfSharedBytes));
    }

    const unsigned* fixedForce() const {return force;}

    void run(const float3* coords,U* dst,cudaStream_t stream,const float* box,const float* db){
        if(!n || !coords || !dst || !box || !db || box[4]!=0 || box[5]!=0)
            throw std::invalid_argument("TIP4P requires a diagonal or XY-tilted box");
        const float width=grouped?water::radius:1.2f;
        int3 dims={int(box[0]/width),int(box[1]/width),int(box[2]/width)};
        if(dims.x<4 || dims.y<3 || dims.z<3 || dims.x>maxCells || dims.y>maxCells ||
           dims.z>maxCells || dims.x*dims.y>maxCells/dims.z || fabsf(box[3])>box[0]*.5f)
            throw std::invalid_argument("unsupported TIP4P box or cell count");
        int count=dims.x*dims.y*dims.z;
        check(cudaMemsetAsync(force,0,3*n*sizeof(unsigned),stream));
        fastpo_ranges<<<(count+255)/256,256,0,stream>>>(count,cells,capacity);
        check(cudaGetLastError());
        if(grouped){
            auto row=static_cast<water::Row*>(xyz);
            water::fastpo_bin_water<<<(n/3+255)/256,256,0,stream>>>(n/3,coords,db,dims,row,cells);
            check(cudaGetLastError());
            water::fastpo_piece_force_water<<<count*3,water::threads,sizeof(water::Scratch),stream>>>(
                n,dims,db,row,cells,force);
        }else{
            auto pos=static_cast<float4*>(xyz);
            fastpo_bin<<<(n+255)/256,256,0,stream>>>(n,coords,db,dims,pos,cells,capacity);
            check(cudaGetLastError());
            fastpo_piece_force<<<count*(charges?pfBlocksQ:1),pfThreads,pfSharedBytes,stream>>>(
                n,db,pos,nullptr,{1.2f,0.f},cells,force,charges,0);
        }
        check(cudaGetLastError());
        fastpo_add<<<(3*n+255)/256,256,0,stream>>>(3*n,reinterpret_cast<const int*>(force),dst);
        check(cudaGetLastError());
    }
};
} // namespace piece_force::tip4p
