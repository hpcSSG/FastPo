// Included by kspace.cu after spline(). One warp per 5x5x4 mesh tile.
// A halo of one point below and two above includes the whole order-4 stencil.
constexpr int capacity=192;

__device__ inline int wrap(int i,int n){return i<0?i+n:(i>=n?i-n:i);}
__device__ inline float periodic(float u,int n) {
    float v=(u-floorf(u))*n;
    return v>=n?0.f:v;
}

__global__ void bin_charges(int n,const float3* xyz,const float* q,int3 g,const Matrix* inv,
                            int* counts,float4* bins,float* rho){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float3 u=inv->times(xyz[i]);
    float x=periodic(u.x,g.x),y=periodic(u.y,g.y),z=periodic(u.z,g.z);
    int id=((int(x)/5)*(g.y/5)+int(y)/5)*(g.z/4)+int(z)/4;
#if __CUDA_ARCH__ >= 700
    // Reserve one consecutive range per distinct tile in this warp.
    // Peers on either side of the capacity boundary take their own path.
    unsigned mask=__activemask();
    unsigned peers=__match_any_sync(mask,id);
    int leader=__ffs(peers)-1;
    int base=0;
    int lane=threadIdx.x%32;
    if(lane==leader)base=atomicAdd(counts+id,__popc(peers));
    int slot=__shfl_sync(mask,base,leader)+__popc(peers&((1u<<lane)-1));
#else
    int slot=atomicAdd(counts+id,1);
#endif
    if(slot<capacity){
        bins[id*capacity+slot]={x,y,z,q[i]};
        return;
    }
    // Dense tile: process surplus charges directly, without clipping the density.
    float wx[4],wy[4],wz[4];
    spline<4,float>(x-int(x),wx,nullptr);
    spline<4,float>(y-int(y),wy,nullptr);
    spline<4,float>(z-int(z),wz,nullptr);
    for(int a=0;a<4;++a)for(int b=0;b<4;++b)for(int c=0;c<4;++c){
        int j=(wrap(int(x)+a-1,g.x)*g.y+wrap(int(y)+b-1,g.y))*g.z+wrap(int(z)+c-1,g.z);
        atomicAdd(rho+j,q[i]*wx[a]*wy[b]*wz[c]);
    }
}

constexpr int warpWidth=32;
constexpr int batch=64;
constexpr int tileWarps=2;
constexpr int pitch=4*capacity;
static_assert(pitch>=448);

// A lane owns two XY columns (14 registers). Stage only three padded 1D
// windows per particle. All lanes read the same two Z vectors and reuse
// the Y factor. This trades extra FMAs on zeros for conflict-free sums.
__global__ void spread_tile(int3 g,int tiles,const int* counts,float4* bins) {
    int tile=blockIdx.x*tileWarps+threadIdx.x/32;
    if(tile>=tiles)return;
    float* partial=reinterpret_cast<float*>(bins);
    int count=min(counts[tile],capacity);
    int baseZ=(tile%(g.z/4))*4;
    int row=tile/(g.z/4);
    int baseY=(row%(g.y/5))*5,baseX=(row/(g.y/5))*5;
    __shared__ __align__(16) float shared[tileWarps][batch][24];
    auto weights=shared[threadIdx.x/32];
    constexpr int groups=64/warpWidth;
    int lane=threadIdx.x%32;
    float sum[groups][7]={};
    for(int off=0;off<count;off+=batch) {
        const int m=min(batch,count-off);
        for(int i=lane;i<m;i+=warpWidth) {
            float4 p=bins[capacity*tile+off+i];
            int ix=int(p.x),iy=int(p.y),iz=int(p.z);
            float wx[4],wy[4],wz[4];
            spline<4,float>(p.x-ix,wx,nullptr);
            spline<4,float>(p.y-iy,wy,nullptr);
            spline<4,float>(p.z-iz,wz,nullptr);
            float* w=weights[i];
            #pragma unroll
            for(int j=0;j<6;j++)reinterpret_cast<float4*>(w)[j]=make_float4(0,0,0,0);
            #pragma unroll
            for(int j=0;j<4;j++){
                w[ix-baseX+j]=p.w*wx[j];
                w[8+iy-baseY+j]=wy[j];
                w[16+iz-baseZ+j]=wz[j];
            }
        }
        __syncwarp();
        #pragma unroll 8
        for(int i=0;i<m;i++) {
            const float* w=weights[i];
            const float4 z0=*reinterpret_cast<const float4*>(w+16);
            const float4 z1=*reinterpret_cast<const float4*>(w+20);
            const float z[]={z0.x,z0.y,z0.z,z0.w,z1.x,z1.y,z1.z};
            #pragma unroll
            for(int a=0;a<groups;a++) {
                float xy=w[(lane+a*warpWidth)/8]*w[8+lane%8];
                #pragma unroll
                for(int j=0;j<7;j++)sum[a][j]=fmaf(xy,z[j],sum[a][j]);
            }
        }
        __syncwarp();
    }
    // Only this warp reads these bins. After the last sync, reuse the same
    // storage for [7][8][8] partials. Empty tiles must overwrite stale data.
    #pragma unroll
    for(int a=0;a<groups;a++){
        #pragma unroll
        for(int j=0;j<7;j++)
            partial[size_t(tile)*pitch+j*64+a*warpWidth+lane]=sum[a][j];
    }
}


// Shift x and y by one stencil point. Only dx,dy < 3 also intersect
// the preceding periodic tile on the corresponding axis.
// Each warp handles the 25 interior columns of one tile. For physical
// z = 4*t ... 4*t+3 the local halo indices are 1,2,3,4. Add 5,6 of
// the preceding tile, and 0 of the following tile for the last point.
__device__ __forceinline__ float4 column(const float* p,ptrdiff_t prev,ptrdiff_t next) {
    return {p[64]+p[prev+320],p[128]+p[prev+384],p[192],p[256]+p[next]};
}
__device__ __forceinline__ float4 operator+(float4 a,float4 b) {
    return {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w};
}
__global__ void assemble_grid(int3 g,int tiles,const float* __restrict__ partial,float* rho) {
    int tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32;
    if(tile>=tiles||lane>=25)return;
    int nx=g.x/5,ny=g.y/5,nz=g.z/4;
    int r=tile/nz;
    int tx=r/ny,ty=r%ny,tz=tile%nz;
    int dx=lane/5,dy=lane%5;
    int x=wrap(5*tx+dx-1,g.x),y=wrap(5*ty+dy-1,g.y);
    const float* p=partial+size_t(tile)*pitch+dx*8+dy;
    ptrdiff_t sx=ptrdiff_t(tx?-1:nx-1)*ny*nz*pitch+5*8;
    ptrdiff_t sy=ptrdiff_t(ty?-1:ny-1)*nz*pitch+5;
    ptrdiff_t prev=ptrdiff_t(tz?-1:nz-1)*pitch;
    ptrdiff_t next=ptrdiff_t(tz==nz-1?1-nz:1)*pitch;
    float4 v=column(p,prev,next);
    if(dx<3)v=v+column(p+sx,prev,next);
    if(dy<3)v=v+column(p+sy,prev,next);
    if(dx<3&&dy<3)v=v+column(p+sx+sy,prev,next);
    float4* grid=reinterpret_cast<float4*>(rho)+(x*g.y+y)*nz+tz;
    *grid=*grid+v; // bin_charges has already deposited any overflow.
}
