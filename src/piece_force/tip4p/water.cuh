#pragma once
// H,H,M group screening. The M site anchors the two hydrogens.
// Each H must stay within 0.09 nm of the anchor for the 1.38 nm guard.
namespace piece_force::water {
constexpr float radius=1.38f;
constexpr int cap=160;
constexpr int threads=512;
constexpr int total=768;
constexpr int entries=4096;
// Each target emits at most cap/32 mask records. Packed pair prefixes
// have 18 bits. The 10-bit target index addresses all shared slots.
static_assert(total<=1024 && entries>=total*(cap/32) && cap*total<(1<<18));
struct Row {
    float4 m;
    float3 u,v; // hydrogen offsets in the closest image
};
struct Scratch {
    Row xyz[total];
    unsigned force[3][3][total];
    unsigned feature[2*cap];
    uint2 masks[entries];
};
struct Layout {
    int start[7],end[7],nsrc,center,layer,threshold;
    float dx,dy,dz,shift,scale;
    unsigned kept,packed;
};

__device__ __forceinline__ float3 relative(float3 p,float3 m,const float* box){
    float y=p.y-m.y;
    float by=nearbyintf(y/box[1]);
    float x=fmaf(-by,box[3],p.x-m.x);
    y=fmaf(-by,box[1],y);
    float z=p.z-m.z;
    x=fmaf(-nearbyintf(x/box[0]),box[0],x);
    z=fmaf(-nearbyintf(z/box[2]),box[2],z);
    if(fmaf(x,x,fmaf(y,y,z*z))>.09f*.09f)asm volatile("trap;");
    return {x,y,z};
}

__global__ void fastpo_bin_water(int n,const float3* pos,const float* box,int3 dims,Row* out,unsigned* cells){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float3 m=pos[3*i+2];
    Row row;
    row.u=relative(pos[3*i],m,box);
    row.v=relative(pos[3*i+1],m,box);
    auto axis=[](float& a,float L,int dim){
        float t=fmaf(-floorf(a/L),L,a),dx=L/dim;
        int c=max(0,min(dim-1,int(t/dx)));
        a=fmaf(-float(c),dx,t);
        return c;
    };
    m.x=fmaf(-floorf(m.y/box[1]),box[3],m.x);
    int ix=axis(m.x,box[0],dims.x),iy=axis(m.y,box[1],dims.y),iz=axis(m.z,box[2],dims.z);
    int cell=(iz*dims.y+iy)*dims.x+ix;
    row.m={m.x,m.y,m.z,float(i)};
    unsigned idx=atomicAdd(cells+2*cell+1,1u);
    if(idx>=cap*(cell+1))asm volatile("trap;");
    out[idx]=row;
}

// Per XY cell, visit three Z layers and only one half of the XY shell.
// The lower layer also sees the central cell. The middle layer handles
// triangular self-cell work. Tilted crossings can span a fourth X cell.
__device__ inline void layout(Layout& l,int3 dims,const float* box,const unsigned* cells){
    using ice::wrap;
    int nx=dims.x,ny=dims.y,nz=dims.z,xy=nx*ny,n=xy*nz;
    int layer=blockIdx.x/n,cell=blockIdx.x%n;
    int ix=cell%nx,iy=cell/nx%ny,iz=cell/xy;
    float dx=box[0]/nx,dy=box[1]/ny,dz=box[2]/nz;
    int offset=iy==0?int(floorf(box[3]/dx)):0;
    l.shift=iy==0?fmaf(-float(offset),dx,box[3]):0.f;
    l.layer=layer;l.dx=dx;l.dy=dy;l.dz=dz;
    l.scale=4095.f/(3.f*fmaxf(dx,fmaxf(dy,dz)));
    float c=__fmaf_ru(l.scale,radius,2.f);
    l.threshold=int(ceilf(__fmul_ru(c,c)))+2;
    l.packed=l.kept=0;
    int sum=0;
    #pragma unroll
    for(int k=0;k<7;k++){
        int index;
        if(k==0)index=wrap(cell+(layer-1)*xy,n);
        else if(k==1)index=cell;
        else if(k==2)index=(iz*ny+iy)*nx+wrap(ix-1,nx);
        else index=(iz*ny+wrap(iy-1,ny))*nx+wrap(ix+offset+k-4,nx);
        uint2 r=reinterpret_cast<const uint2*>(cells)[index];
        l.start[k]=r.x;
        int len=r.y-r.x;
        if(k==0)l.nsrc=len;
        if(k==1)l.center=layer==1?len:0;
        if((k==1&&layer!=0)||(k==6&&iy!=0))len=0;
        if(k==0)len=0;
        sum+=len;
        l.end[k]=sum;
    }
}

__device__ inline void stageRow(Scratch& s,int j,Row row){
    s.xyz[j]=row;
    #pragma unroll
    for(int a=0;a<3;a++){
        s.force[a][0][j]=s.force[a][1][j]=s.force[a][2][j]=0;
    }
}
__device__ inline void stage(Layout& l,Scratch& s,const Row* rows){
    int tid=threadIdx.x,lane=tid%32;
    if(tid<cap){
        int x=0,y=0,z=0,h=-16777216;
        if(tid<l.nsrc){
            Row row=rows[l.start[0]+tid];
            row.m.z=fmaf(float(l.layer-1),l.dz,row.m.z);
            stageRow(s,tid,row);
            x=quantize(row.m.x,l.dx,l.scale);y=quantize(row.m.y,l.dy,l.scale);
            z=quantize(row.m.z,l.dz,l.scale);
            h=-((x*x+y*y+z*z-l.threshold)>>1);
        }
        int i=swizzle(tid);
        s.feature[i]=packHalf(float(x),float(y));
        s.feature[i+32]=packHalf(float(z),0.f)|(halfUp(float(h)/2048.f)<<16);
    }
    for(int i=tid;i<((l.end[6]+31)&~31);i+=threads){
        Row row{};bool keep=false;
        if(i<l.end[6]){
            int k=i<l.end[1]?1:i<l.end[2]?2:i<l.end[3]?3:i<l.end[4]?4:i<l.end[5]?5:6;
            row=rows[l.start[k]+i-l.end[k-1]];
            if(k==2)row.m.x-=l.dx;
            if(k>2){row.m.x=fmaf(float(k-4),l.dx,row.m.x)-l.shift;row.m.y-=l.dy;}
            float ax=fmaxf(0.f,fmaxf(-row.m.x,row.m.x-l.dx));
            float ay=fmaxf(0.f,fmaxf(-row.m.y,row.m.y-l.dy));
            float az=l.layer==1?0.f:fmaxf(0.f,l.layer==0?row.m.z:l.dz-row.m.z);
            keep=fmaf(ax,ax,fmaf(ay,ay,az*az))<radius*radius;
        }
        unsigned mask=__ballot_sync(~0u,keep);
        unsigned start=0;
        if(!lane&&mask)start=atomicAdd(&l.kept,__popc(mask));
        int j=l.nsrc+__shfl_sync(~0u,start,0)+__popc(mask&below(lane));
        if(keep&&j<total)stageRow(s,j,row);
    }
}

__device__ inline void publish(Layout& l,Scratch& s,int a) {
    int lane=threadIdx.x%32;
    bool valid=a<l.nsrc+int(l.kept);
    unsigned tx=0,tz=0;
    float bias=0;
    if(valid){
        float4 p=s.xyz[a].m;
        int x=quantize(p.x,l.dx,l.scale),y=quantize(p.y,l.dy,l.scale),z=quantize(p.z,l.dz,l.scale);
        tx=packHalf(float(x),float(y));tz=packHalf(float(z),2048.f);
        bias=float(-((x*x+y*y+z*z)>>1)-1);
    }
    unsigned masks[cap/32],n=0;
    #pragma unroll
    for(int j=0;j<cap/32;j++){
        unsigned mask=0;
        if(32*j<l.nsrc){
            mask=geometricMask(tx,tz,bias,s.feature,j);
            if(!valid)mask=0;
            if(a<l.center)mask&=~below(a+1-32*j);
        }
        masks[j]=mask;
        n+=__popc(mask)+(mask?1u<<18:0);
    }
    unsigned scan=n;
    #pragma unroll
    for(int i=1;i<32;i*=2){
        unsigned v=__shfl_up_sync(~0u,scan,i);
        if(lane>=i)scan+=v;
    }
    unsigned first=0;
    if(lane==31&&scan)first=atomicAdd(&l.packed,scan);
    unsigned start=__shfl_sync(~0u,first,31)+scan-n;
    unsigned index=start>>18,pairs=start&262143;
    #pragma unroll
    for(int j=0;j<cap/32;j++)if(masks[j]){
        if(index<entries)s.masks[index]={(pairs<<14)|(j<<10)|a,masks[j]};
        ++index;pairs+=__popc(masks[j]);
    }
}
struct Force {
    uint3 f[3];
    __device__ __forceinline__ void flush(Scratch& s,int i) const {
        #pragma unroll
        for(int k=0;k<3;k++){
            atomicAdd(s.force[k][0]+i,f[k].x);
            atomicAdd(s.force[k][1]+i,f[k].y);
            atomicAdd(s.force[k][2]+i,f[k].z);
        }
    }
};

__device__ __forceinline__ float3 site(const Row& r,int k){
    float3 d=k==0?r.u:k==1?r.v:float3{};
    return {r.m.x+d.x,r.m.y+d.y,r.m.z+d.z};
}
// The molecule screen only builds candidates. All nine site pairs still
// apply the original 1.2 nm cutoff. Within a molecule use the three
// exclusion terms exactly once and omit the singular direct interaction.
template<bool same>
__device__ __forceinline__ void contacts(Force& acc,const Row& a,const Row& b,Scratch& s,int j){
    #pragma unroll
    for(int k=0;k<3;k++){
        float3 r=site(b,k);
        uint3 neg{};
        #pragma unroll
        for(int i=0;i<3;i++){
            if(same && i>=k)continue;
            float3 p=site(a,i);
            float x=p.x-r.x,y=p.y-r.y,z=p.z-r.z;
            float r2=fmaf(x,x,fmaf(y,y,z*z));
            float qi=i==2?-1.1794f:.5897f,qj=k==2?-1.1794f:.5897f;
            float ir=rsqrtf(r2);
            float radial=(138.93545764498f*(qi*qj))*((same?0.f:ir*(ir*ir))-ice::correction(r2));
            float fixed=r2<1.2f*1.2f?radial*65536.f:0.f;
            unsigned fx=unsigned(__float2int_rn(x*fixed));
            unsigned fy=unsigned(__float2int_rn(y*fixed));
            unsigned fz=unsigned(__float2int_rn(z*fixed));
            acc.f[i].x+=fx;acc.f[i].y+=fy;acc.f[i].z+=fz;
            neg.x-=fx;neg.y-=fy;neg.z-=fz;
        }
        if(same){
            acc.f[k].x+=neg.x;acc.f[k].y+=neg.y;acc.f[k].z+=neg.z;
        } else {
            atomicAdd(s.force[k][0]+j,neg.x);
            atomicAdd(s.force[k][1]+j,neg.y);
            atomicAdd(s.force[k][2]+j,neg.z);
        }
    }
}

__device__ inline void consume(Scratch& s,unsigned packed) {
    unsigned pairs=packed&262143,records=packed>>18;
    if(records>entries)asm volatile("trap;");
    unsigned begin=pairs*threadIdx.x/threads,end=pairs*(threadIdx.x+1)/threads;
    if(begin==end)return;
    unsigned index=0;
    #pragma unroll
    for(unsigned step=entries/2;step;step>>=1){
        unsigned next=index+step;
        if(next<records && (s.masks[next].x>>14)<=begin)index=next;
    }
    uint2 record=s.masks[index];
    unsigned mask=record.y,skip=begin-(record.x>>14);
    while(skip){mask&=mask-1;--skip;}
    int a=record.x&1023;
    Row p=s.xyz[a];
    Force acc{};
    #pragma unroll 1
    for(unsigned i=begin;i<end;i++){
        if(!mask){
            record=s.masks[++index];
            mask=record.y;
            int next=record.x&1023;
            if(next!=a){
                acc.flush(s,a);a=next;p=s.xyz[a];acc=Force{};
            }
        }
        int j=((record.x>>10)&15)*32+__ffs(mask)-1;
        mask&=mask-1;
        contacts<false>(acc,p,s.xyz[j],s,j);
    }
    acc.flush(s,a);
}

__global__ __launch_bounds__(threads) void fastpo_piece_force_water(int n,int3 dims,const float* box,
                               const Row* rows,const unsigned* cells,unsigned* force){
    extern __shared__ __align__(16) unsigned char storage[];
    Scratch& s=*reinterpret_cast<Scratch*>(storage);
    __shared__ Layout l;
    int t=threadIdx.x;
    if(!t)layout(l,dims,box,cells);
    __syncthreads();
    stage(l,s,rows);
    __syncthreads();
    if(l.nsrc+l.kept>total)asm volatile("trap;");
    for(int i=t;(i&~31)<l.center+int(l.kept);i+=threads)
        publish(l,s,i+l.nsrc-l.center);
    __syncthreads();
    consume(s,l.packed);
    __syncthreads();
    for(int i=t;i<l.nsrc+int(l.kept);i+=threads){
        int idx=3*int(s.xyz[i].m.w);
        Force self{};
        if(i<l.center)contacts<true>(self,s.xyz[i],s.xyz[i],s,i);
        #pragma unroll
        for(int k=0;k<3;k++){
            unsigned x=s.force[k][0][i]+self.f[k].x;
            unsigned y=s.force[k][1][i]+self.f[k].y;
            unsigned z=s.force[k][2][i]+self.f[k].z;
            if(x|y|z){
                atomicAdd(force+idx+k,x);
                atomicAdd(force+n+idx+k,y);
                atomicAdd(force+2*n+idx+k,z);
            }
        }
    }
}
} // namespace piece_force::water
