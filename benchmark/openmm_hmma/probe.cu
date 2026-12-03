#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <limits>
#include <cstdlib>
#include "screen.cuh"
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));return 2;} } while(0)
__global__ void probe(const float4* a,const float4* b,const float4* origins,const unsigned* validity,unsigned* out,float scale,int K,float cutoff) {
 __shared__ unsigned scratch[64]; unsigned l=threadIdx.x,t=blockIdx.x,i=t*32+l;
 bool va=(validity[t]& (1u<<l))!=0;
 unsigned scalar=fastpoScreenMask(a[i],b[i],origins[t],va,va,scale,K,scratch,1);
 unsigned tensor=fastpoScreenMask(a[i],b[i],origins[t],va,va,scale,K,scratch,2);
 unsigned truth=0; float4 p=a[i],q=b[i];
 for(int j=0;j<32;j++) {
  float xx=__shfl_sync(~0u,q.x,j), yy=__shfl_sync(~0u,q.y,j),zz=__shfl_sync(~0u,q.z,j);
  float dx=p.x-xx,dy=p.y-yy,dz=p.z-zz;
  float r2=dx*dx+dy*dy+dz*dz;
  if(va&&(validity[t]&(1u<<j))&&r2<cutoff*cutoff) truth|=1u<<j;
 }
 out[i*3]=scalar;out[i*3+1]=tensor;out[i*3+2]=truth;
}
int main(int argc,char**argv) {
 const int tiles=8192,n=tiles*32; const float R=argc>1?float(std::atof(argv[1])):1.f;
 if(!(R>=1.e-6f&&R<=1.e6f)) return 2;
 const float scale=std::ldexp(1.f,7-std::ilogb(R));
 const double c=1.735957026481628418;
 const double radius=std::nextafter(double(R)*(1.+std::ldexp(1.,-15)),INFINITY);
 const double B=std::nextafter(std::nextafter(double(scale)*radius,INFINITY)+c,INFINITY);
 int K=int(std::ceil(std::nextafter(B*B,INFINITY)))+4;
 std::vector<float4>a(n),b(n),o(tiles);std::vector<unsigned>valid(tiles,~0u),out(n*3);
 std::mt19937 rng(731);std::uniform_real_distribution<float>u(-1.f,1.f);
 for(int t=0;t<tiles;t++) {
  float offset=(t%4==0?1.e6f:t%4==1?-1.e6f:0.f)*R; o[t]=make_float4(offset,offset,offset,0);
  for(int l=0;l<32;l++) {
   int i=t*32+l;a[i]=make_float4(offset+u(rng)*3*R,offset+u(rng)*3*R,offset+u(rng)*3*R,0);
   b[i]=make_float4(offset+u(rng)*3*R,offset+u(rng)*3*R,offset+u(rng)*3*R,0);
   if(t%8==0) b[i]=make_float4(a[i].x+std::nextafter(R,l&1?0.f:INFINITY),a[i].y,a[i].z,0);
  }
  if(t%17==0) a[t*32].x=std::numeric_limits<float>::quiet_NaN();
  if(t%19==0) b[t*32+1].z=INFINITY;
  if(t%23==0) a[t*32+2].y=offset+100.f*R;
  if(t%29==0) {valid[t]=0x0001ffffu;for(int l=17;l<32;l++)a[t*32+l]=b[t*32+l]=make_float4(NAN,NAN,NAN,0);}
 }
 float4 *da,*db,*doo;unsigned *dv,*dout;
 CK(cudaMalloc(&da,n*sizeof(float4)));CK(cudaMalloc(&db,n*sizeof(float4)));CK(cudaMalloc(&doo,tiles*sizeof(float4)));CK(cudaMalloc(&dv,tiles*4));CK(cudaMalloc(&dout,n*3*4));
 CK(cudaMemcpy(da,a.data(),n*sizeof(float4),cudaMemcpyHostToDevice));CK(cudaMemcpy(db,b.data(),n*sizeof(float4),cudaMemcpyHostToDevice));CK(cudaMemcpy(doo,o.data(),tiles*sizeof(float4),cudaMemcpyHostToDevice));CK(cudaMemcpy(dv,valid.data(),tiles*4,cudaMemcpyHostToDevice));
 probe<<<tiles,32>>>(da,db,doo,dv,dout,scale,K,R);CK(cudaGetLastError());CK(cudaDeviceSynchronize());CK(cudaMemcpy(out.data(),dout,n*3*4,cudaMemcpyDeviceToHost));
 unsigned mismatch=0,fn=0;for(int i=0;i<n;i++){mismatch+=out[i*3]!=out[i*3+1];fn+=__builtin_popcount(out[i*3+2]&~out[i*3+1]);}
 printf("cutoff=%.9g tiles=%d bits=%d K=%d scalar_hmma_mismatches=%u false_negatives=%u\n",R,tiles,n*32,K,mismatch,fn);
 cudaFree(da);cudaFree(db);cudaFree(doo);cudaFree(dv);cudaFree(dout);return mismatch||fn?1:0;
}
