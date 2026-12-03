// Independent integer-feature tensor screen. All 32 lanes must participate.
#ifndef FASTPO_OPENMM_SCREEN_CUH
#define FASTPO_OPENMM_SCREEN_CUH
__device__ __forceinline__ unsigned fpPack(float x,float y) {
 unsigned r; asm("{.reg .b16 a,b; cvt.rn.f16.f32 a,%1; cvt.rn.f16.f32 b,%2; mov.b32 %0,{a,b};}":"=r"(r):"f"(x),"f"(y)); return r;
}
__device__ __forceinline__ float fpHalfUp(float x) {
 float r; asm("{.reg .b16 h; cvt.rp.f16.f32 h,%1; cvt.f32.f16 %0,h;}":"=f"(r):"f"(x)); return r;
}
__device__ __forceinline__ unsigned fpSwizzle(unsigned i) { return (i&16)+8*(i&1)+((i>>1)&7); }
__device__ __forceinline__ unsigned fastpoScreenMask(float4 a,float4 b,float4 origin,bool validA,bool validB,float scale,int K,unsigned* warpShared,int mode) {
 const unsigned full=0xffffffffu; unsigned lane=threadIdx.x&31;
 if(!validA) a=origin; if(!validB) b=origin;
 float ax=__fmul_rn(__fsub_rn(a.x,origin.x),scale), ay=__fmul_rn(__fsub_rn(a.y,origin.y),scale), az=__fmul_rn(__fsub_rn(a.z,origin.z),scale);
 float bx=__fmul_rn(__fsub_rn(b.x,origin.x),scale), by=__fmul_rn(__fsub_rn(b.y,origin.y),scale), bz=__fmul_rn(__fsub_rn(b.z,origin.z),scale);
 bool safe=scale>0.f && scale<3.402823466e38f && K>=4 && K<=4194304 && ax>=-1024.f&&ax<=1023.f&&ay>=-1024.f&&ay<=1023.f&&az>=-1024.f&&az<=1023.f&&bx>=-1024.f&&bx<=1023.f&&by>=-1024.f&&by<=1023.f&&bz>=-1024.f&&bz<=1023.f;
 if(!__all_sync(full,safe)) return full;
 int x=__float2int_rn(ax), y=__float2int_rn(ay), z=__float2int_rn(az);
 int sx=__float2int_rn(bx),sy=__float2int_rn(by),sz=__float2int_rn(bz);
 float bias=float(-((x*x+y*y+z*z)>>1)-1);
 int H=-((sx*sx+sy*sy+sz*sz-K)>>1);
 float w=fpHalfUp(float(H)*(1.f/2048.f));
 if(mode==1) {
  unsigned mask=0;
  for(int j=0;j<32;j++) {
   int xx=__shfl_sync(full,sx,j),yy=__shfl_sync(full,sy,j),zz=__shfl_sync(full,sz,j);
   float ww=__shfl_sync(full,w,j);
   float score=float(x*xx+y*yy+z*zz)+2048.f*ww+bias;
   mask|=(unsigned(!(__float_as_uint(score)>>31))<<j);
  }
  return mask;
 }
 unsigned tx=fpPack(float(x),float(y)),tz=fpPack(float(z),2048.f);
 unsigned idx=fpSwizzle(lane); warpShared[idx]=fpPack(float(sx),float(sy)); warpShared[idx+32]=fpPack(float(sz),w); __syncwarp();
 unsigned g=lane>>2,part=lane&3,row=g+16*(part>>1);
 unsigned x0=__shfl_sync(full,tx,row),z0=__shfl_sync(full,tz,row),x1=__shfl_sync(full,tx,row+8),z1=__shfl_sync(full,tz,row+8);
 unsigned aa=(part&1)?z0:x0,bb=(part&1)?z1:x1;
 float c0=__shfl_sync(full,bias,row),c1=__shfl_sync(full,bias,row+8);
 unsigned lo=0,hi=0;
 #pragma unroll
 for(unsigned j=0;j<8;j++) {
  unsigned si=fpSwizzle(16*((g&3)>>1)+2*(7-j)+(g&1));
  unsigned feature=warpShared[si+((part&1)?32:0)]; if((part>>1)!=(g>>2)) feature=0;
  float d0,d1,d2,d3;
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%8,%8};":"=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3):"r"(aa),"r"(bb),"r"(feature),"f"(c0),"f"(c1));
  lo=(lo<<1)|(__float_as_uint(d1)>>31); lo=(lo<<1)|(__float_as_uint(d0)>>31);
  hi=(hi<<1)|(__float_as_uint(d3)>>31); hi=(hi<<1)|(__float_as_uint(d2)>>31);
 }
 unsigned combined=lo|(hi<<16),from=4*(lane&7)+2*(lane>>4);
 unsigned u=__shfl_sync(full,combined,from),v=__shfl_sync(full,combined,from+1);
 unsigned result=~((lane&8)?(u>>16)|(v&0xffff0000u):(u&0xffffu)|(v<<16));
 __syncwarp(); // All reads finish before the next call reuses warpShared.
 return result;
}
#endif
