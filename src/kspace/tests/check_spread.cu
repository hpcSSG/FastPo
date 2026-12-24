// nvcc -std=c++17 -Isrc/kspace src/kspace/tests/check_spread.cu src/kspace/kspace.cu -lcufft -o check_spread
#include "kspace.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Device {
    T* p;
    explicit Device(size_t n){check(cudaMalloc(&p,n*sizeof(T)));}
    ~Device(){cudaFree(p);}
    void upload(const T* src,size_t n){check(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));}
};

// Independent scalar order-4 window. Work on unwrapped fractional coordinates.
struct Axis {
    int idx[4];
    double w[4];
    Axis(double f,int n) {
        double cell=std::floor(f*n),t=f*n-cell,x=t-.5,u=x*x;
        double a=.03082843329736319+.25*u;
        double b=x*(.1509898531226818+u*(.02008822825088398+u*(1.782680552147439+
                 u*(-8.121904193347387+u*11.80983677981722))));
        w[0]=a-b;w[1]=1-t-a+3*b;w[2]=t-a-3*b;w[3]=a+b;
        for(int i=0;i<4;++i)idx[i]=((int(cell)+i-1)%n+n)%n;
    }
};

void run(int nx,int ny,int nz) {
    constexpr int count=1027;
    fastpo::KSpace solver(nx,ny,nz,4);
    Device<float3> xyz(count);
    Device<float> q(count),box(6);
    std::vector<float3> pos(count);
    std::vector<float> charge(count),out(nx*ny*nz);
    std::mt19937 rng(17);
    for(float tilt:{0.f,2.f,-2.f}) {
        const float b[]={8,16,4,tilt,0,0};
        box.upload(b,6);
        solver.refresh(box.p,0);
        // Dense spill, sparse with empty neighbors, fully cleared, then refill.
        for(int n:{count,11,1,count}) {
            std::vector<double> ref(out.size(),0);
            for(int i=0;i<n;++i) {
                // Dyadic coordinates make the tilted Cartesian conversion exact.
                // Over 900 charges in the first tile, plus periodic halo overlap.
                auto draw=[&](){return i>=64 ? float(rng()%32)/256 :
                                               float(int(rng()%1024)-512)/256;};
                float x=draw(),y=draw(),z=draw();
                if(i==0){x=-1;y=2;z=0;}
                if(i==1){x=-1.f/256;y=255.f/256;z=511.f/256;}
                pos[i]={b[0]*x+tilt*y,b[1]*y,b[2]*z};
                charge[i]=n==1 ? 0.f : (i%3 ? .625f : -1.f);
                Axis X(x,nx),Y(y,ny),Z(z,nz);
                for(int j=0;j<4;++j)for(int k=0;k<4;++k)for(int l=0;l<4;++l)
                    ref[(X.idx[j]*ny+Y.idx[k])*nz+Z.idx[l]]+=charge[i]*X.w[j]*Y.w[k]*Z.w[l];
            }
            xyz.upload(pos.data(),n);
            q.upload(charge.data(),n);
            solver.spread(n,xyz.p,q.p,0);
            check(cudaMemcpy(out.data(),solver.charge_grid(),out.size()*sizeof(float),cudaMemcpyDeviceToHost));
            double err=0,norm=0,worst=0;
            for(size_t i=0;i<ref.size();++i) {
                double d=out[i]-ref[i];
                err+=d*d;norm+=ref[i]*ref[i];worst=std::max(worst,std::abs(d));
            }
            double rel=norm>0 ? std::sqrt(err/norm) : std::sqrt(err);
            std::printf("SPREAD %dx%dx%d xy=%g n=%d relL2=%g maxAbs=%g\n",nx,ny,nz,tilt,n,rel,worst);
            if(!(rel<2e-5 && worst<1e-4 && (norm>0 || err==0)))
                throw std::runtime_error("order-4 spread mismatch");
        }
    }
}

int main() try {
    run(25,15,12); // odd tile count, partial final block
    run(5,5,4);    // periodic neighbors alias the same tile
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
