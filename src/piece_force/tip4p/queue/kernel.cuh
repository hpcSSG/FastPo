#pragma once
#include "../../screen.cuh"

// One uniform dispatch for the H,H,M group and one for oxygen. Cells hold
// local coordinates with the original, group-local atom index in float4.w.
#ifndef PF_MERGE_Z
#define PF_MERGE_Z 1
#endif
#ifndef PF_QUEUE_SIZE
#define PF_QUEUE_SIZE 4096
#endif
#ifndef PF_THREADS
#define PF_THREADS 384
#endif
#ifndef PF_SOURCES
#define PF_SOURCES 256
#endif
#ifndef PF_UNROLL
#define PF_UNROLL 2
#endif
constexpr int pfThreads = PF_THREADS;
constexpr int pfBlocksQ = 6;

namespace piece_force {
struct Split { float cutoff,alpha; };
namespace ice {
constexpr int sources=PF_SOURCES, slots=1024, chunks=sources/32;
static_assert(pfThreads>=32 && pfThreads<=512 && pfThreads%32==0);
static_assert(sources<=352 && sources%32==0);
static_assert(PF_QUEUE_SIZE>0 && PF_QUEUE_SIZE<=4096 && !(PF_QUEUE_SIZE&(PF_QUEUE_SIZE-1)));
struct Scratch {
    float4 pos[slots];
    unsigned fx[slots],fy[slots],fz[slots];
    unsigned feature[2*sources];
    uint2 queue[PF_QUEUE_SIZE];
};
struct Info {
    int start[8],prefix[8];
    int center,centerStart,sourceCount,planeCount,layer,threshold;
    float dx,dy,dz,scale,shift;
    unsigned kept,reserved;
    bool active,seam;
};

__device__ __forceinline__ int wrap(int i,int n) {
    return i<0?i+n:(i>=n?i-n:i);
}
__device__ __forceinline__ float divApprox(float a,float b) {
    float x;
    asm("div.approx.ftz.f32 %0,%1,%2;":"=f"(x):"f"(a),"f"(b));
    return x;
}

// Slots 0..2 are vertical source cells. Slots 3..6 are the half-shell
// plane. Slot 7 is either the center target against the lower Z neighbor
// or the extra periodic X column required by an XY-tilted Y boundary.
__device__ inline void configure(Info& m,const float* box,const unsigned* ranges,
                                 float cutoff,bool charge) {
    int nx=int(__fdiv_rn(box[0],cutoff)),ny=int(__fdiv_rn(box[1],cutoff));
    int nz=int(__fdiv_rn(box[2],cutoff));
    if(nx<3 || ny<3 || nz<3) asm volatile("trap;");
    int xy=nx*ny,n=xy*nz,tile=blockIdx.x/n,cell=blockIdx.x%n;
    int ix=cell%nx,iy=cell/nx%ny,iz=cell/xy;
    int layer=charge?tile/2:1;
    float dx=divApprox(box[0],float(nx)),dy=divApprox(box[1],float(ny));
    float dz=divApprox(box[2],float(nz));
    int offset=iy==0?int(floorf(box[3]/dx)):0;
    m.shift=iy==0?fmaf(-float(offset),dx,box[3]):0.f;
    m.layer=layer;
    int len[8];
    #pragma unroll
    for(int k=0;k<8;k++) {
        int j;
        if(k<3)j=wrap(cell+(k-1)*xy,n);
        else if(k==6)j=(iz*ny+iy)*nx+wrap(ix-1,nx);
        else j=(iz*ny+wrap(iy-1,ny))*nx+wrap(ix+offset+(k==7?2:k-4),nx);
        uint2 bounds=reinterpret_cast<const uint2*>(ranges)[j];
        m.start[k]=bounds.x;
        len[k]=bounds.y-bounds.x;
    }
    int extra=0;
    m.seam=iy==0 && (!charge || tile%2);
    if(charge && tile==0) {
        m.start[7]=m.start[1];
        extra=len[1];
    } else if(m.seam) {
        extra=len[7];
    }
    // The two sibling CTAs must make the same merge decision. Do not
    // merge across a tilted seam. Check capacity before any filtering.
    bool merge=PF_MERGE_Z && charge && layer!=1 && iy!=0 &&
        len[layer]+len[3]+len[4]+len[5]+len[6]+(layer==0?len[1]:0)<=slots;
    if(merge && tile%2) { m.active=false; return; }
    m.active=true;
    if(charge) {
        #pragma unroll
        for(int k=0;k<3;k++) if(k!=layer)len[k]=0;
        if(!merge) {
            if(tile%2)len[3]=len[4]=0;
            else len[5]=len[6]=0;
        }
    }
    m.centerStart=len[0];
    m.center=(charge && tile%2)?0:len[1];
    m.sourceCount=len[0]+len[1]+len[2];
    if(m.sourceCount>sources) asm volatile("trap;");
    len[7]=extra;
    int sum=0;
    #pragma unroll
    for(int k=0;k<8;k++) {
        if(k==3)sum=0;
        sum+=len[k];
        m.prefix[k]=sum;
    }
    m.planeCount=sum;
    m.kept=m.reserved=0;
    m.dx=dx;m.dy=dy;m.dz=dz;
    m.scale=__fdiv_rn(4095.f,__fmul_rn(3.f,fmaxf(dx,fmaxf(dy,dz))));
    float c=__fmaf_ru(m.scale,cutoff,__uint_as_float(0x3fde33d7));
    m.threshold=int(ceilf(__fmul_ru(c,c)))+2;
}

// Encode molecule and site once. H,H,M have exactly the charge ratios
// +1,+1,-2. The low 22 bits are the molecule index, the next two the site.
__device__ __forceinline__ void put(Scratch& s,int i,float4 p,bool charge) {
    unsigned id=unsigned(p.w);
    p.w=__uint_as_float(charge?((id/3)|((id%3)<<22)):id);
    s.pos[i]=p;
    s.fx[i]=s.fy[i]=s.fz[i]=0;
}
__device__ inline void stage(Info& m,Scratch& s,const float4* pos,float cutoff,bool charge) {
    int tid=threadIdx.x,lane=tid%32;
    for(int tid=threadIdx.x;tid<sources;tid+=pfThreads) {
        int x=0,y=0,z=0,h=-16777216;
        if(tid<m.sourceCount) {
            int k=tid<m.prefix[0]?0:(tid<m.prefix[1]?1:2);
            int id=m.start[k]+tid-(k?m.prefix[k-1]:0);
            float4 p=pos[id];
            p.z=__fmaf_rn(m.dz,float(k-1),p.z);
            put(s,tid,p,charge);
            float eps=m.dz*1.e-4f;
            if(p.z>-cutoff-eps && p.z<cutoff+m.dz+eps) {
                x=quantize(p.x,m.dx,m.scale);
                y=quantize(p.y,m.dy,m.scale);
                z=quantize(p.z,m.dz,m.scale);
                h=-((x*x+y*y+z*z-m.threshold)>>1);
            }
        }
        unsigned i=swizzle(tid);
        s.feature[i]=packHalf(float(x),float(y));
        s.feature[i+32]=packHalf(float(z),0.f)|(halfUp(float(h)/2048.f)<<16);
    }
    for(int i=tid;i<((m.planeCount+31)&~31);i+=pfThreads) {
        bool keep=false;
        float4 p{};
        if(i<m.planeCount) {
            int k=i<m.prefix[3]?3:i<m.prefix[4]?4:i<m.prefix[5]?5:i<m.prefix[6]?6:7;
            p=pos[m.start[k]+i-(k==3?0:m.prefix[k-1])];
            if(k==7) {
                if(m.seam) {
                    p.x+=2.f*m.dx-m.shift;
                    p.y-=m.dy;
                }
            } else {
                p.x=__fmaf_rn(m.dx,float(k<6?k-4:-1),p.x);
                if(k<6)p.x-=m.shift;
                p.y=__fmaf_rn(m.dy,float(k<6?-1:0),p.y);
            }
            float ax=fmaxf(-p.x,p.x-m.dx),ay=fmaxf(-p.y,p.y-m.dy);
            ax=fmaxf(ax,0.f); ay=fmaxf(ay,0.f);
            float d2=fmaf(ax,ax,ay*ay);
            keep=d2<cutoff*cutoff;
            if(m.layer!=1) {
                float az=fmaxf(0.f,(m.layer==0?p.z:m.dz-p.z)-m.dz*1.e-4f);
                keep=keep && fmaf(az,az,d2)<cutoff*cutoff;
            }
        }
        unsigned mask=__ballot_sync(~0u,keep);
        unsigned base=0;
        if(!lane && mask)base=atomicAdd(&m.kept,__popc(mask));
        base=__shfl_sync(~0u,base,0);
        unsigned j=m.sourceCount+base+__popc(mask&below(lane));
        if(keep && j<slots)put(s,j,p,charge);
    }
}
__device__ __forceinline__ int masksFor(const Info& m,const Scratch& s,int base,
                                          unsigned (&masks)[chunks]) {
    int target=base+int(threadIdx.x%32);
    int a=target<m.center?m.centerStart+target:m.sourceCount+target-m.center;
    bool valid=target<int(m.kept)+m.center;
    unsigned tx=0,tz=0;
    float bias=__uint_as_float(0xcac00002);
    if(valid) {
        float4 p=s.pos[a];
        int x=quantize(p.x,m.dx,m.scale),y=quantize(p.y,m.dy,m.scale),z=quantize(p.z,m.dz,m.scale);
        tx=packHalf(float(x),float(y)); tz=packHalf(float(z),2048.f);
        bias=float(-((x*x+y*y+z*z)>>1)-1);
    }
    int end=m.centerStart+m.center;
    int sourceEnd=base+32<=m.center?end:m.sourceCount;
    #pragma unroll
    for(int j=0;j<chunks;j++) {
        unsigned mask=0;
        if(32*j<sourceEnd) {
            mask=geometricMask(tx,tz,bias,s.feature,j);
            if(!valid)mask=0;
            if(target<m.center)mask&=below(m.centerStart-32*j)|
                (~below(m.centerStart+target+1-32*j)&below(end-32*j));
        }
        masks[j]=mask;
    }
    return a;
}

__device__ __forceinline__ void publish(Info& m,Scratch& s,int a,const unsigned (&masks)[chunks]) {
    unsigned lane=threadIdx.x%32,n=0;
    #pragma unroll
    for(int i=0;i<chunks;i++)n+=__popc(masks[i])+((masks[i]!=0)?1u<<18:0);
    unsigned scan=n;
    #pragma unroll
    for(unsigned i=1;i<32;i*=2) {
        unsigned x=__shfl_up_sync(~0u,scan,i);
        if(lane>=i)scan+=x;
    }
    unsigned base=0;
    if(lane==31 && scan)base=atomicAdd(&m.reserved,scan);
    unsigned start=__shfl_sync(~0u,base,31)+scan-n;
    unsigned pairIndex=start&262143,recordIndex=start>>18;
    #pragma unroll
    for(int i=0;i<chunks;i++)if(masks[i]) {
        if(recordIndex<PF_QUEUE_SIZE)
            s.queue[recordIndex]=make_uint2((pairIndex<<14)|(i<<10)|a,masks[i]);
        pairIndex+=__popc(masks[i]);
        recordIndex++;
    }
}

__device__ __forceinline__ float correction(float r2) {
    float t=r2-.72f;
    float p=.000243450981f;
    p=fmaf(p,t,.00462990972f);p=fmaf(p,t,-.0278806514f);
    p=fmaf(p,t,.114936811f);p=fmaf(p,t,-.375424586f);
    p=fmaf(p,t,.936807172f);p=fmaf(p,t,-1.74846659f);
    p=fmaf(p,t,2.39546231f);p=fmaf(p,t,-2.33735950f);
    return fmaf(p,t,1.47972958f);
}
__device__ __forceinline__ void add(Scratch& s,int idx,uint3 f) {
    atomicAdd(s.fx+idx,f.x);atomicAdd(s.fy+idx,f.y);atomicAdd(s.fz+idx,f.z);
}
template<bool Charge>
__device__ __forceinline__ void pair(Scratch& s,float4 a,int b,float cutoff2,uint3& sum) {
    float4 v=s.pos[b];
    float x=a.x-v.x,y=a.y-v.y,z=a.z-v.z;
    float r2=fmaf(x,x,fmaf(y,y,z*z));
    if(r2>=cutoff2)return;
    float ir=rsqrtf(r2),i2=ir*ir,radial;
    if constexpr(Charge) {
        unsigned i=__float_as_uint(a.w),j=__float_as_uint(v.w);
        bool excluded=((i^j)&0x3fffff)==0;
        float q=(i>>23)?-1.1794f:.5897f;
        float qj=(j>>23)?-1.1794f:.5897f;
        radial=(138.93545764498f*(q*qj))*((excluded?0.f:ir*i2)-correction(r2));
    } else {
        float i6=i2*i2*i2;
        float u=fmaxf(0.f,r2*ir-1.f);
        radial=fmaf(i6*i2,fmaf(12.f*3.5896738234890435e-06f,i6,-6.f*.0035590260803366387f),
                    (u*u*ir)*fmaf(-4.f*.58922322243492764f,u,3.f*.20675558521772397f));
    }
    float fixed=radial*65536.f;
    unsigned dx=unsigned(__float2int_rn(x*fixed)),dy=unsigned(__float2int_rn(y*fixed));
    unsigned dz=unsigned(__float2int_rn(z*fixed));
    sum.x+=dx;sum.y+=dy;sum.z+=dz;
    add(s,b,make_uint3(0u-dx,0u-dy,0u-dz));
}

template<bool Charge>
__device__ inline void consume(Info& m,Scratch& s,float cutoff2) {
    int records=m.reserved>>18;
    if(records>PF_QUEUE_SIZE) {
        // A dense cell can exceed the compact queue. Recompute the masks
        // instead of consuming a partial queue or dropping any contacts.
        for(int base=threadIdx.x&~31;base<m.center+int(m.kept);base+=pfThreads) {
            unsigned masks[chunks];
            int a=masksFor(m,s,base,masks);
            if(base+int(threadIdx.x%32)>=m.center+int(m.kept))continue;
            uint3 sum{};
            float4 p=s.pos[a];
            #pragma unroll 1
            for(int j=0;j<chunks;j++)while(masks[j]) {
                int b=32*j+__ffs(masks[j])-1;
                masks[j]&=masks[j]-1;
                pair<Charge>(s,p,b,cutoff2,sum);
            }
            add(s,a,sum);
        }
        return;
    }
    unsigned pairs=m.reserved&262143;
    unsigned begin=pairs*threadIdx.x/pfThreads,end=pairs*(threadIdx.x+1)/pfThreads;
    if(begin==end)return;
    unsigned index=0;
    #pragma unroll
    for(unsigned step=PF_QUEUE_SIZE/2;step;step>>=1) {
        unsigned next=index+step;
        if(next<records && (s.queue[next].x>>14)<=begin)index=next;
    }
    uint2 item=s.queue[index];
    unsigned skip=begin-(item.x>>14);
    unsigned mask=item.y;
    // Select the first assigned bit with a fixed-depth rank search.
    unsigned bits=mask,shift=0;
    #pragma unroll
    for(int step=16;step;step/=2) {
        unsigned low=below(step),count=__popc(bits&low);
        bool upper=skip>=count;
        skip-=upper?count:0;
        shift+=upper?step:0;
        bits=upper?bits>>step:bits&low;
    }
    mask&=~0u<<shift;
    int a=item.x&1023;
    float4 p=s.pos[a];
    uint3 sum{};
    constexpr int unroll=PF_UNROLL;
    #pragma unroll unroll
    for(unsigned i=begin;i<end;i++) {
        if(!mask) {
            item=s.queue[++index];
            mask=item.y;
            int next=item.x&1023;
            if(next!=a) {
                add(s,a,sum);
                a=next;p=s.pos[a];sum=uint3{};
            }
        }
        int b=((item.x>>10)&15)*32+__ffs(mask)-1;
        mask&=mask-1;
        pair<Charge>(s,p,b,cutoff2,sum);
    }
    add(s,a,sum);
}
} // namespace ice
} // namespace piece_force
constexpr int pfSharedBytes=sizeof(piece_force::ice::Scratch);

extern "C" __global__ __launch_bounds__(pfThreads) void fastpo_piece_force(
        int stride,const float* box,const float4* positions,const float2*,
        piece_force::Split split,const unsigned* cells,unsigned* force,bool charge,int flags) {
    using namespace piece_force::ice;
    extern __shared__ __align__(16) unsigned char storage[];
    Scratch& s=*reinterpret_cast<Scratch*>(storage);
    __shared__ Info m;
    if(threadIdx.x==0) {
        if(flags || stride>3*(1<<22))asm volatile("trap;");
        configure(m,box,cells,split.cutoff,charge);
    }
    __syncthreads();
    if(!m.active)return;
    stage(m,s,positions,split.cutoff,charge);
    __syncthreads();
    if(m.sourceCount+m.kept>slots)asm volatile("trap;");
    for(int base=threadIdx.x&~31;base<m.center+int(m.kept);base+=pfThreads) {
        unsigned masks[chunks];
        int a=masksFor(m,s,base,masks);
        publish(m,s,a,masks);
    }
    __syncthreads();
    if(charge)consume<true>(m,s,split.cutoff*split.cutoff);
    else consume<false>(m,s,split.cutoff*split.cutoff);
    __syncthreads();
    for(unsigned i=threadIdx.x;i<m.sourceCount+m.kept;i+=pfThreads) {
        unsigned id=__float_as_uint(s.pos[i].w);
        if(charge)id=3*(id&0x3fffff)+(id>>22);
        unsigned x=s.fx[i],y=s.fy[i],z=s.fz[i];
        if(x|y|z) {
            atomicAdd(force+id,x);
            atomicAdd(force+stride+id,y);
            atomicAdd(force+2*stride+id,z);
        }
    }
}
