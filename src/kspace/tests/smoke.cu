// cuPO-free GPU regression. Run on both the tiled and generic assignment paths.
#include "kspace.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using U=unsigned long long;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void require(bool ok){if(!ok)throw std::runtime_error("FastPo KSpace regression");}
template<class T> struct Device {
    T* p;
    explicit Device(size_t n){check(cudaMalloc(&p,n*sizeof(T)));}
    ~Device(){cudaFree(p);}
};

void run(int dim,int order){
    constexpr int n=512, stride=n+17;
    constexpr U sentinel=12345;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    fastpo::KSpace m(dim,dim,16,order);
    Device<float> box(6),q(n);
    Device<float3> x(n);
    Device<U> f(3*stride);
    bool rejected=false;
    try{m.convolve(stream);}catch(const std::logic_error&){rejected=true;}
    require(rejected);
    const float b[]={8.f,8.f,8.f,1.f,0.f,0.f};
    check(cudaMemcpy(box.p,b,sizeof(b),cudaMemcpyHostToDevice));
    m.refresh(box.p,stream);
    std::vector<float3> pos(n);
    std::vector<float> charge(n);
    for(int i=0;i<n;++i){
        // More than 192 particles in the same tile: exercise spill handling.
        pos[i]={.625f+(i%8)/16.f,.25f+(i%13)/16.f,.5f+(i%7)/16.f};
        charge[i]=i%2?1.f:-1.f;
    }
    auto eval=[&](bool mirror){
        std::vector<U> ans(3*stride,sentinel);
        auto coords=pos;
        if(mirror)for(auto& p:coords){p.x=-p.x;p.y=-p.y;p.z=-p.z;}
        check(cudaMemcpy(x.p,coords.data(),n*sizeof(float3),cudaMemcpyHostToDevice));
        check(cudaMemcpy(q.p,charge.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(f.p,ans.data(),ans.size()*sizeof(U),cudaMemcpyHostToDevice));
        m.execute(n,x.p,q.p,f.p,stride,stream);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(ans.data(),f.p,ans.size()*sizeof(U),cudaMemcpyDeviceToHost));
        for(int k=0;k<3;++k)for(int i=n;i<stride;++i)require(ans[k*stride+i]==sentinel);
        return ans;
    };
    auto a=eval(false),bneg=eval(true);
    for(int i=0;i<n;i+=2){pos[i].x+=1.f;pos[i].y+=8.f;pos[i].z-=8.f;}
    auto c=eval(false);
    double norm=0,inv=0,wrap=0;
    for(size_t j=0;j<a.size();++j){
        double f0=double((long long)(a[j]-sentinel))*0x1p-32;
        double fi=double((long long)(bneg[j]-sentinel))*0x1p-32;
        double fw=double((long long)(c[j]-sentinel))*0x1p-32;
        norm+=f0*f0;inv+=(fi+f0)*(fi+f0);wrap+=(fw-f0)*(fw-f0);
    }
    require(norm>0);
    std::printf("SMOKE mesh=%d order=%d inversion=%g lattice_shift=%g\n",
                dim,order,std::sqrt(inv/norm),std::sqrt(wrap/norm));
    require(std::sqrt(inv/norm)<.001 && std::sqrt(wrap/norm)<.001);
    for(float& v:charge)v=0;
    for(U v:eval(false))require(v==sentinel);
    check(cudaStreamDestroy(stream));
}
int main() try {
    run(20,4);run(19,4);run(19,6);
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
