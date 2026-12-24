#include "kspace.hpp"
#include "radial.hpp"
#include <cufft.h>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

namespace fastpo {
namespace {
void check(cudaError_t rc){
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void check(cufftResult rc){
    if(rc!=CUFFT_SUCCESS) throw std::runtime_error("cuFFT error "+std::to_string(int(rc)));
}
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n){check(cudaMalloc(&p,n*sizeof(T)));}
    ~Buffer(){cudaFree(p);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};
struct Plan {
    cufftHandle h{};
    Plan(int3 g, cufftType type){check(cufftPlan3d(&h,g.x,g.y,g.z,type));}
    ~Plan(){cufftDestroy(h);}
};
struct Matrix {
    float xx,xy,xz,yy,yz,zz;
    __device__ float3 times(float3 p) const {
        return {xx*p.x+xy*p.y+xz*p.z,yy*p.y+yz*p.z,zz*p.z};
    }
    __device__ float3 transpose(float3 p) const {
        return {xx*p.x,xy*p.x+yy*p.y,xz*p.x+yz*p.y+zz*p.z};
    }
};
__global__ void update_box(const float* b, Matrix* dst) {
    float ax=1.f/b[0],by=1.f/b[1],cz=1.f/b[2];
    *dst={ax,-ax*b[3]*by,ax*(b[3]*by*b[5]-b[4])*cz,by,-by*b[5]*cz,cz};
}

// Order 4: compact C2 window fitted to public scalar weight samples.
// Symmetry and constant second central moment leave one odd polynomial.
// Its derivative supplies the adjoint force. Order 6: cardinal B-spline.
template<int P,class T>
__host__ __device__ inline void spline(T t,T* w,T* deriv) {
    if constexpr(P==4){
        const T x=t-T(.5), u=x*x;
        constexpr T a=T(.03082843329736319), b=T(.1509898531226818);
        constexpr T c=T(.02008822825088398), d=T(1.782680552147439);
        constexpr T e=T(-8.121904193347387), h=T(11.80983677981722);
        T even=a+T(.25)*u;
        T odd=x*(b+u*(c+u*(d+u*(e+u*h))));
        w[0]=even-odd;w[1]=(1-t)-even+3*odd;
        w[2]=t-even-3*odd;w[3]=even+odd;
        if(deriv){
            T de=T(.5)*x,db=b+u*(3*c+u*(5*d+u*(7*e+u*9*h)));
            deriv[0]=de-db;deriv[1]=-1-de+3*db;
            deriv[2]=1-de-3*db;deriv[3]=de+db;
        }
        return;
    }
    w[0]=1-t;w[1]=t;
    #pragma unroll
    for(int p=3;p<=P;++p){
        if(p==P && deriv){
            deriv[0]=-w[0];
            #pragma unroll
            for(int j=1;j<P-1;++j) deriv[j]=w[j-1]-w[j];
            deriv[P-1]=w[P-2];
        }
        T norm=T(1)/T(p-1);
        w[p-1]=t*w[p-2]*norm;
        #pragma unroll
        for(int j=p-2;j>=1;--j)
            w[j]=((t+T(p-1-j))*w[j-1]+(T(j+1)-t)*w[j])*norm;
        w[0]*=(1-t)*norm;
    }
}

#include "tiled.cuh"

template<int P>
void append_deconvolution(int n,std::vector<float>& out){
    for(int k=0;k<n;++k){
        double amplitude2=0;
        for(int sample=0;sample<16;++sample){
            double w[P],re=0.,im=0.;
            spline<P,double>(sample/16.,w,nullptr);
            for(int i=0;i<P;++i){
                double theta=2*radial::pi*(i-P/2+1)*k/n;
                re+=w[i]*std::cos(theta);im+=w[i]*std::sin(theta);
            }
            amplitude2+=re*re+im*im;
        }
        out.push_back(float(16./amplitude2));
    }
}
__device__ int signed_index(int i,int n){return i>n/2?i-n:i;}

// cuFFT uses the unnormalized R2C/C2R convention. No additional 1/N here.
__global__ void build_influence(int3 g,int modes,const Matrix* inv,const float* corr,
                                const float* lut,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=modes)return;
    if(i==0){out[0]=0;return;}
    int j=i/(g.z/2+1),z=i%(g.z/2+1),x=j/g.y,y=j%g.y;
    Matrix m=*inv;
    float3 k=m.transpose({float(signed_index(x,g.x)),float(signed_index(y,g.y)),float(z)});
    float k2=k.x*k.x+k.y*k.y+k.z*k.z;
    float t=sqrtf(k2)*float(2*radial::pi*radial::R*radial::bins/radial::xmax);
    if(t>=radial::bins){out[i]=0;return;}
    int a=int(t);
    float v=fmaf(t-a,lut[a+1]-lut[a],lut[a]);
    float scale=float(radial::coupling/radial::pi)*m.xx*m.yy*m.zz;
    out[i]=scale*v/k2*corr[x]*corr[g.x+y]*corr[g.x+g.y+z];
}
__global__ void multiply(int count, cufftComplex* rho,const float* influence) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    auto v=rho[i];float h=influence[i];
    rho[i]={v.x*h,v.y*h};
}

template<int P,bool Gradient>
struct Axis {
    int idx[P];
    float w[P],dw[P];
    __device__ __forceinline__ Axis(float u,int n,int scale){
        float t=(u-floorf(u))*n;
        int base=int(t);
        spline<P,float>(t-base,w,Gradient?dw:nullptr);
        #pragma unroll
        for(int j=0;j<P;++j){
            int i=base+j-P/2+1;
            idx[j]=scale*(i<0?i+n:(i>=n?i-n:i));
        }
    }
};

template<int P>
__global__ void spread_charge(int n,const float3* xyz,const float* q,int3 g,
                              const Matrix* inv,float* rho){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float3 u=inv->times(xyz[i]);
    Axis<P,false> x(u.x,g.x,g.y*g.z),y(u.y,g.y,g.z),z(u.z,g.z,1);
    float charge=q[i];
    #pragma unroll
    for(int a=0;a<P;++a){
        float qx=charge*x.w[a];
        #pragma unroll
        for(int b=0;b<P;++b){
            int offset=x.idx[a]+y.idx[b];
            float qxy=qx*y.w[b];
            #pragma unroll
            for(int c=0;c<P;++c)atomicAdd(rho+offset+z.idx[c],qxy*z.w[c]);
        }
    }
}

// Differentiate the interpolated potential. Factor the separable stencil so
// all three components reuse the same potential loads and z contractions.
template<int P>
__global__ void interpolate_force(int n,const float3* xyz,const float* q,int3 g,
        const Matrix* inv,const float* __restrict__ phi,unsigned long long* f,int stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Matrix m=*inv;
    float3 u=m.times(xyz[i]);
    Axis<P,true> x(u.x,g.x,g.y*g.z),y(u.y,g.y,g.z),z(u.z,g.z,1);
    float dx=0,dy=0,dz=0;
    #pragma unroll
    for(int a=0;a<P;++a){
        float sum=0,ysum=0,zsum=0;
        #pragma unroll
        for(int b=0;b<P;++b){
            int offset=x.idx[a]+y.idx[b];
            float v=0,d=0;
            #pragma unroll
            for(int c=0;c<P;++c){
                float p=phi[offset+z.idx[c]];
                v=fmaf(z.w[c],p,v); d=fmaf(z.dw[c],p,d);
            }
            sum=fmaf(y.w[b],v,sum);ysum=fmaf(y.dw[b],v,ysum);zsum=fmaf(y.w[b],d,zsum);
        }
        dx=fmaf(x.dw[a],sum,dx);dy=fmaf(x.w[a],ysum,dy);dz=fmaf(x.w[a],zsum,dz);
    }
    float3 grad=m.transpose({dx*g.x,dy*g.y,dz*g.z});
    float scale=-q[i]*0x1p32f;
    atomicAdd(f+i,(unsigned long long)__float2ll_rn(scale*grad.x));
    atomicAdd(f+i+stride,(unsigned long long)__float2ll_rn(scale*grad.y));
    atomicAdd(f+i+2*stride,(unsigned long long)__float2ll_rn(scale*grad.z));
}
void validate(int n,const float3* xyz,const float* q) {
    if(n<=0 || n>std::numeric_limits<int>::max()/3 || !xyz || !q)
        throw std::invalid_argument("invalid particle count or buffers");
}
}

struct KSpace::Impl {
    int3 g;
    int order,mesh,modes;
    int tiles;
    Buffer<int> counts;
    Buffer<float4> bins;
    Buffer<Matrix> inv;
    Buffer<float> real,influence,corr,lut;
    Buffer<cufftComplex> freq;
    Plan forward,backward;
    enum Stage{unbound,ready,assigned,solved} stage=unbound;
    Impl(int3 size,int p):
        g(size),order(p),mesh(g.x*g.y*g.z),modes(g.x*g.y*(g.z/2+1)),
        tiles(p==4 && g.x%5==0 && g.y%5==0 && g.z%4==0 && mesh<1000000000?mesh/100:0),
        counts(tiles?tiles:1),bins(tiles?size_t(tiles)*capacity:1),
        inv(1),real(mesh),influence(modes),corr(g.x+g.y+g.z),lut(radial::bins+1),
        freq(modes),forward(g,CUFFT_R2C),backward(g,CUFFT_C2R){
        std::vector<float> correction;
        for(int dim:{g.x,g.y,g.z}){
            if(order==4) append_deconvolution<4>(dim,correction);
            else append_deconvolution<6>(dim,correction);
        }
        check(cudaMemcpy(corr.p,correction.data(),correction.size()*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(lut.p,radial::table().data(),(radial::bins+1)*sizeof(float),cudaMemcpyHostToDevice));
    }
};

KSpace::KSpace(int x,int y,int z,int p){
    if((p!=4&&p!=6)||x<p||y<p||z<p || int64_t(x)*y>(std::numeric_limits<int>::max()-256)/z)
        throw std::invalid_argument("invalid mesh or spline order");
    impl_=std::make_unique<Impl>(make_int3(x,y,z),p);
}
KSpace::~KSpace()=default;
void KSpace::refresh(const float* box,cudaStream_t s){
    if(!box)throw std::invalid_argument("null box");
    auto& w=*impl_;
    update_box<<<1,1,0,s>>>(box,w.inv.p);
    check(cudaGetLastError());
    build_influence<<<(w.modes+255)/256,256,0,s>>>(w.g,w.modes,w.inv.p,w.corr.p,w.lut.p,w.influence.p);
    check(cudaGetLastError());w.stage=Impl::ready;
}
void KSpace::spread(int n,const float3* xyz,const float* q,cudaStream_t s){
    validate(n,xyz,q);
    auto& w=*impl_;
    if(w.stage==Impl::unbound)throw std::logic_error("refresh box first");
    check(cudaMemsetAsync(w.real.p,0,w.mesh*sizeof(float),s));
    if(w.tiles){
        check(cudaMemsetAsync(w.counts.p,0,w.tiles*sizeof(int),s));
        bin_charges<<<(n+127)/128,128,0,s>>>(n,xyz,q,w.g,w.inv.p,w.counts.p,w.bins.p,w.real.p);
        check(cudaGetLastError());
        spread_tile<<<(w.tiles+tileWarps-1)/tileWarps,tileWarps*32,0,s>>>(w.g,w.tiles,w.counts.p,w.bins.p);
        check(cudaGetLastError());
        assemble_grid<<<(w.tiles+3)/4,128,0,s>>>(w.g,w.tiles,reinterpret_cast<const float*>(w.bins.p),w.real.p);
    }else if(w.order==4)spread_charge<4><<<(n+127)/128,128,0,s>>>(n,xyz,q,w.g,w.inv.p,w.real.p);
    else spread_charge<6><<<(n+127)/128,128,0,s>>>(n,xyz,q,w.g,w.inv.p,w.real.p);
    check(cudaGetLastError());w.stage=Impl::assigned;
}
const float* KSpace::charge_grid() const {
    if(impl_->stage!=Impl::assigned)throw std::logic_error("no assigned charge grid");
    return impl_->real.p;
}
void KSpace::convolve(cudaStream_t s){
    auto& w=*impl_;
    if(w.stage!=Impl::assigned)throw std::logic_error("spread charges first");
    check(cufftSetStream(w.forward.h,s));check(cufftSetStream(w.backward.h,s));
    check(cufftExecR2C(w.forward.h,w.real.p,w.freq.p));
    multiply<<<(w.modes+255)/256,256,0,s>>>(w.modes,w.freq.p,w.influence.p);
    check(cudaGetLastError());
    check(cufftExecC2R(w.backward.h,w.freq.p,w.real.p));
    w.stage=Impl::solved;
}
void KSpace::gather(int n,const float3* xyz,const float* q,unsigned long long* f,int stride,cudaStream_t s){
    validate(n,xyz,q);
    if(!f||stride<n||stride>std::numeric_limits<int>::max()/3)
        throw std::invalid_argument("invalid force buffer/stride");
    auto& w=*impl_;
    if(w.stage!=Impl::solved)throw std::logic_error("convolve first");
    if(w.order==4)interpolate_force<4><<<(n+127)/128,128,0,s>>>(n,xyz,q,w.g,w.inv.p,w.real.p,f,stride);
    else interpolate_force<6><<<(n+127)/128,128,0,s>>>(n,xyz,q,w.g,w.inv.p,w.real.p,f,stride);
    check(cudaGetLastError());
}
void KSpace::execute(int n,const float3* xyz,const float* q,unsigned long long* f,int stride,cudaStream_t s){
    spread(n,xyz,q,s);convolve(s);gather(n,xyz,q,f,stride,s);
}
}
