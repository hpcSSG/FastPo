#pragma once
#include <array>
#include <cmath>
#include <vector>

namespace fastpo::radial {
// Match the smooth radial term used by the TIP4P/Ice piece_force adapter.
// c(r^2) = -L'(r)/r with L the long potential, R = 1.2 nm.
// These coefficients fit excluded-pair samples, not a general cutoff model.
constexpr double R=1.2, coupling=138.93545764498;
constexpr double pi=3.14159265358979323846;
constexpr int bins=16384;
constexpr double xmax=64.;
constexpr std::array<double,10> coefficients{
    1.47972958, -2.33735950, 2.39546231, -1.74846659, .936807172,
    -.375424586, .114936811, -.0278806514, .00462990972, .000243450981
};

inline double radial_derivative(double r) {
    // d[r L(r)]/dr = L(r) - r^2 c(r^2), L(R) = 1/R.
    double t=r*r-.72, c=0., integral=0.;
    for (int i=int(coefficients.size())-1; i>=0; --i) {
        c=c*t+coefficients[i];
        integral+=coefficients[i]*(std::pow(.72,i+1)-std::pow(t,i+1))/(i+1);
    }
    return 1/R+.5*integral-r*r*c;
}

// Fourier(L)(k) = 4 pi / kappa^2 times this cosine integral, kappa=2 pi |k|.
// Integrate the smooth derivative rather than subtracting two singular terms.
// Precompute once. The device interpolates in x=kappa R, retaining the tail.
inline const std::vector<float>& table() {
    static const auto lut=[](){
        constexpr int N=48;
        std::array<double,N> nodes{}, weights{};
        for(int i=0;i<N;++i){
            double z=std::cos(pi*(i+.75)/(N+.5)), dp=0.;
            for(int it=0;it<16;++it){
                double prev=1.,p=z;
                for(int j=2;j<=N;++j){
                    double next=((2*j-1)*z*p-(j-1)*prev)/j;
                    prev=p; p=next;
                }
                dp=N*(z*p-prev)/(z*z-1);
                z-=p/dp;
                if(std::abs(p/dp)<1.e-15) break;
            }
            nodes[i]=.5*(z+1);
            weights[i]=R*radial_derivative(R*nodes[i])/((1-z*z)*dp*dp);
        }
        std::vector<float> values(bins+1);
        for(int j=0;j<=bins;++j){
            double val=0.;
            for(int i=0;i<N;++i) val+=weights[i]*std::cos(nodes[i]*j*xmax/bins);
            values[j]=float(val);
        }
        return values;
    }();
    return lut;
}
}
