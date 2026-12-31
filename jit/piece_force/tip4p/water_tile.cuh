#pragma once
// Included within the caller's water namespace.
struct Layout {
    int start[7],end[7],nsrc,center,layer,threshold;
    float dx,dy,dz,shift,scale;
    unsigned kept,packed;
};

__device__ inline int localize(float3& m,const float* box,int3 dims){
    auto axis=[](float& a,float L,int dim){
        float t=fmaf(-floorf(a/L),L,a),dx=L/dim;
        int c=max(0,min(dim-1,int(t/dx)));
        a=fmaf(-float(c),dx,t);
        return c;
    };
    m.x=fmaf(-floorf(m.y/box[1]),box[3],m.x);
    int ix=axis(m.x,box[0],dims.x),iy=axis(m.y,box[1],dims.y),iz=axis(m.z,box[2],dims.z);
    int cell=(iz*dims.y+iy)*dims.x+ix;
    return cell;
}

// One contiguous, fixed-capacity segment per cell. Never advance the
// readable end past the segment, even on an overflowing input.
__device__ inline unsigned binRow(Row& row,float3 m,int i,const float* box,
                                  int3 dims,unsigned* cells){
    int cell=localize(m,box,dims);
    row.m={m.x,m.y,m.z,float(i)};
    unsigned idx=atomicAdd(cells+2*cell+1,1u);
    if(idx>=cap*(cell+1)){
        atomicMin(cells+2*cell+1,unsigned(cap*(cell+1)));
        return ~0u;
    }
    return idx;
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
    for(int a=0;a<sites;a++){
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
#if defined(FASTPO_WARP_RING) && FASTPO_WARP_RING
    // Compact targets with a nonempty mask by source group. At most
    // total targets per group, including triangular center-cell work.
    #pragma unroll
    for(int j=0;j<cap/32;j++){
        unsigned active=__ballot_sync(~0u,masks[j]!=0);
        if(active){
            int base=lane==0?atomicAdd(&s.counts[j],__popc(active)):0;
            base=__shfl_sync(~0u,base,0);
            if(masks[j]){
                int rank=__popc(active & ((1u<<lane)-1));
                s.masks[j*total+base+rank]=make_uint2(a,masks[j]);
            }
        }
    }
#else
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
#endif
}
