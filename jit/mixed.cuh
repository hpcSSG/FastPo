// CUDA direct-space complement for three-site waters. Packed order is
// [OHH triplets, solute atoms]. OpenMM can reorder its arrays at every step.
extern "C" __global__ void gather(int n,int nw,const float4* pos,const int* order,
    const int* map,float3* x,int nx,int ny,int nz,const float* box,
    unsigned* sizes,int* members,unsigned* status,const float3* ref,unsigned* dirty) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int a=map[order[i]];
    float4 p=pos[i];
    float3 v=make_float3(p.x,p.y,p.z);
    if(!isfinite(v.x)||!isfinite(v.y)||!isfinite(v.z)){
        atomicOr(status,1u);v=make_float3(0,0,0);
    }
    x[a]=v;
    if(a>=3*nw || a%3==0){
        // Unwrapped displacement is conservative across coordinate wrapping.
        float3 old=ref[a];
        float dx=v.x-old.x,dy=v.y-old.y,dz=v.z-old.z;
        if(dx*dx+dy*dy+dz*dz>=.0399f*.0399f)atomicExch(dirty,1u);
    }
    if(a>=3*nw){
        int c=localize(v,box,make_int3(nx,ny,nz));
        unsigned j=atomicAdd(sizes+c,1u);
        if(j<512)members[c*512+j]=a-3*nw;
        else atomicOr(status,16u);
    }
}
__device__ inline float3 image(float3 a,float3 b,const float* L){
    float3 d=make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
    d.x-=L[0]*nearbyintf(d.x/L[0]);
    d.y-=L[1]*nearbyintf(d.y/L[1]);
    d.z-=L[2]*nearbyintf(d.z/L[2]);
    return d;
}
__device__ inline int neighbor(int c,int k,int nx,int ny,int nz){
    int a=ice::wrap(c%nx+k%3-1,nx);
    int b=ice::wrap(c/nx%ny+(k/3)%3-1,ny);
    int z=ice::wrap(c/(nx*ny)+k/9-1,nz);
    return (z*ny+b)*nx+a;
}
__device__ inline void plusForce(float3* f,float3 v){
    atomicAdd(&f->x,v.x);atomicAdd(&f->y,v.y);atomicAdd(&f->z,v.z);
}
__device__ inline float normsq(float3 d){return d.x*d.x+d.y*d.y+d.z*d.z;}
__device__ inline float3 waterParam(int k){
    return make_float3(k==0?QO:QH,k==0?SIG:0.f,k==0?EPS:0.f);
}
template<bool energy> __device__ inline void interact(float3 d,float3 a,float3 b,
    float3 &sum,float3* other,double& e,float weight){
    float r2=normsq(d);
    if(r2>=RC2)return;
    float inv=rsqrtf(r2),qq=KE*a.x*b.x;
    float sr=.5f*(a.y+b.y)*inv;
    float s2=sr*sr,s6=s2*s2*s2,lj=4.f*sqrtf(a.z*b.z)*s6;
    float scale=qq*screened(r2,inv)+6.f*lj*(2.f*s6-1.f)*inv*inv;
    float3 v=make_float3(scale*d.x,scale*d.y,scale*d.z);
    sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;
    if(other)plusForce(other,make_float3(-v.x,-v.y,-v.z));
    if(energy)e+=weight*double(qq*inv*erfcf(ALPHA*sqrtf(r2))+lj*(s6-1.f));
}
// One warp compacts a row. Water entries hold packed oxygen indices. Solute
// entries hold solute IDs. Keep both spans separate for uniform branches.
__device__ inline void emit(int* row,int& count,int lane,bool pass,int id){
    unsigned mask=__ballot_sync(~0u,pass);
    int slot=count+__popc(mask&below(lane));
    if(pass && slot<1024)row[slot]=id;
    count+=__popc(mask);
}
extern "C" __global__ void rebuild(int nw,int ns,int nx,int ny,int nz,
    const float* box,const float3* x,const unsigned* excluded,
    const Row* rows,const unsigned* cells,const unsigned* sizes,const int* members,
    const unsigned* dirty,int* list,int2* span,unsigned* status){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=ns || !*dirty)return;
    int idx=3*nw+i;
    float3 p=x[idx],tmp=p;
    int center=localize(tmp,box,make_int3(nx,ny,nz));
    int *row=list+1024*i,count=0;
    for(int k=0;k<27;k++){
        int c=neighbor(center,k,nx,ny,nz);
        for(unsigned j=cells[2*c];j<cells[2*c+1];j+=32){
            bool valid=j+lane<cells[2*c+1];
            int t=valid?3*int(rows[j+lane].m.w):0;
            emit(row,count,lane,valid&&normsq(image(p,x[t],box))<WMASK2,t);
        }
    }
    int nwater=count;
    for(int k=0;k<27;k++){
        int c=neighbor(center,k,nx,ny,nz);
        unsigned size=min(512u,sizes[c]);
        for(unsigned j=0;j<size;j+=32){
            bool valid=j+lane<size;
            int t=valid?members[512*c+j+lane]:0;
            valid=valid && i!=t && normsq(image(p,x[3*nw+t],box))<SMASK2
                && !(excluded[i*((ns+31)/32)+t/32]&(1u<<(t%32)));
            emit(row,count,lane,valid,t);
        }
    }
    if(!lane){
        if(count>1024)atomicOr(status,64u);
        span[i]=make_int2(min(nwater,1024),min(count,1024));
    }
}
extern "C" __global__ void save_positions(int n,const float3* x,float3* ref,const unsigned* dirty){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && *dirty)ref[i]=x[i];
}
// Water-solute is evaluated once. Solute-solute is directed, with half energy.
extern "C" __global__ void mixed_force(int nw,int ns,const float* box,const float3* x,
    const float3* params,const int* list,const int2* span,float3* out,double* energy,int want){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=ns)return;
    int idx=3*nw+i;
    float3 p=x[idx],a=params[i],sum={};
    double e=0;
    int2 range=span[i];
    for(int j=lane;j<range.x;j+=32){
        int t=list[i*1024+j];
        #pragma unroll
        for(int h=0;h<3;h++){
            float3 v=image(p,x[t+h],box);
            if(want)interact<true>(v,a,waterParam(h),sum,out+t+h,e,1);
            else interact<false>(v,a,waterParam(h),sum,out+t+h,e,1);
        }
    }
    for(int j=range.x+lane;j<range.y;j+=32){
        int t=list[i*1024+j];
        float3 v=image(p,x[3*nw+t],box);
        if(want)interact<true>(v,a,params[t],sum,nullptr,e,.5f);
        else interact<false>(v,a,params[t],sum,nullptr,e,.5f);
    }
    for(int k=16;k;k/=2){
        sum.x+=__shfl_down_sync(~0u,sum.x,k);
        sum.y+=__shfl_down_sync(~0u,sum.y,k);
        sum.z+=__shfl_down_sync(~0u,sum.z,k);
        if(want)e+=__shfl_down_sync(~0u,e,k);
    }
    if(!lane){out[idx]=sum;if(want)atomicAdd(energy,e);}
}
// Monte Carlo volume trials and energy queries also need water-water energy.
extern "C" __global__ void water_energy(int nw,int nx,int ny,int nz,const float* box,
        const float3* x,const Row* rows,const unsigned* cells,double* energy){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=nw)return;
    float3 p=x[3*i];
    int center=localize(p,box,make_int3(nx,ny,nz));
    double e=0;
    for(int k=0;k<27;k++){
        int c=neighbor(center,k,nx,ny,nz);
        for(unsigned j=cells[2*c]+lane;j<cells[2*c+1];j+=32){
            int t=int(rows[j].m.w);
            if(i>=t || normsq(image(x[3*i],x[3*t],box))>radius*radius)continue;
            #pragma unroll
            for(int a=0;a<3;a++){
                #pragma unroll
                for(int b=0;b<3;b++){
                    float r2=normsq(image(x[3*i+a],x[3*t+b],box));
                    if(r2<RC2){
                        float inv=rsqrtf(r2);
                        e+=double(KE*waterParam(a).x*waterParam(b).x*inv*erfcf(ALPHA*sqrtf(r2)));
                        if(!a&&!b){
                            float sr=SIG*inv,s2=sr*sr,s6=s2*s2*s2;
                            e+=double(4.f*EPS*s6*(s6-1.f));
                        }
                    }
                }
            }
        }
    }
    for(int k=16;k;k/=2)e+=__shfl_down_sync(~0u,e,k);
    if(!lane)atomicAdd(energy,e);
}
extern "C" __global__ void scatter(int n,int stride,const int* order,const int* map,
            const float3* src,unsigned long long* dest,unsigned* status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    // The preceding kernels have finished in this stream. Bit 8 stays
    // constant throughout scatter, so a replay never writes a partial force.
    if(i>=n || (*status&8u))return;
    float3 f=src[map[order[i]]];
    if(!(fabsf(f.x)<0x1p31f && fabsf(f.y)<0x1p31f && fabsf(f.z)<0x1p31f)){
        atomicOr(status,32u);return;
    }
    atomicAdd(dest+i,(unsigned long long)__float2ll_rn(f.x*0x1p32f));
    atomicAdd(dest+i+stride,(unsigned long long)__float2ll_rn(f.y*0x1p32f));
    atomicAdd(dest+i+2*stride,(unsigned long long)__float2ll_rn(f.z*0x1p32f));
}
