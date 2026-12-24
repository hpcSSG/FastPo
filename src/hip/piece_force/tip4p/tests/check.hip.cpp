// hipcc -std=c++17 -O3 -ffp-contract=off tests/check.hip.cpp -o check && ./check
#include "../host.cuh"
#include <algorithm>
#include <cstdint>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using U = unsigned long long;
using Box = std::array<float, 6>;
using Sites = std::vector<float3>;

void check(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}
template<class T> struct Device {
    T* p;
    explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n*sizeof(T))); }
    ~Device() { hipFree(p); }
    void upload(const T* src, size_t n) {
        check(hipMemcpy(p, src, n*sizeof(T), hipMemcpyHostToDevice));
    }
};

// Wrap each site separately so the two hydrogens may be in different
// periodic images from M. Lengths are in nm. Orient the bisector along X.
float3 wrap(float3 p, const Box& b) {
    float yshift = std::floor(p.y/b[1]);
    p.x -= yshift*b[3];
    p.y -= yshift*b[1];
    p.x -= std::floor(p.x/b[0])*b[0];
    p.z -= std::floor(p.z/b[2])*b[2];
    return p;
}

void add_water(Sites& q, Sites& o, const Box& box, float3 p, float sign) {
    const double angle = 52.26*std::acos(-1.)/180.;
    const float hx = float(.09572*std::cos(angle))*sign;
    const float hy = float(.09572*std::sin(angle));
    o.push_back(wrap(p, box));
    q.push_back(wrap({p.x+hx, p.y+hy, p.z}, box));
    q.push_back(wrap({p.x+hx, p.y-hy, p.z}, box));
    q.push_back(wrap({p.x+sign*.01577f, p.y, p.z}, box));
}

// Enumerate images and all unordered site pairs in double precision. No
// mesh, cell indices, device helpers or single-precision fixed-point math.
std::vector<double> reference(const Sites& p, bool charges, const Box& b, std::vector<int>& contacts) {
    constexpr double coef[] = {1.47972958, -2.33735950, 2.39546231, -1.74846659,
        .936807172, -.375424586, .114936811, -.0278806514, .00462990972, .000243450981};
    constexpr double q[] = {.5897, .5897, -1.1794};
    const int n = int(p.size());
    std::vector<double> force(3*n);
    for (int i=0; i<n; ++i) for (int j=0; j<i; ++j) {
        double best = 1e20;
        double d[3]{};
        for (int a=-1; a<=1; ++a) for (int c=-1; c<=1; ++c) for (int k=-1; k<=1; ++k) {
            const double x = double(p[i].x)-p[j].x-a*b[0]-c*b[3];
            const double y = double(p[i].y)-p[j].y-c*b[1];
            const double z = double(p[i].z)-p[j].z-k*b[2];
            const double r2 = x*x+y*y+z*z;
            if (r2 < best) {
                best = r2;
                d[0] = x; d[1] = y; d[2] = z;
            }
        }
        const double r = std::sqrt(best);
        if (std::abs(r-1.2) < 1e-4) throw std::runtime_error("ambiguous cutoff fixture");
        if (r >= 1.2) continue;
        ++contacts[i];
        ++contacts[j];
        double radial;
        if (charges) {
            double smooth = 0.;
            for (int m=0; m<10; ++m) smooth += coef[m]*std::pow(best-.72, m);
            // Intra-water pairs contribute the reciprocal cancellation only.
            radial = 138.93545764498*q[i%3]*q[j%3]*
                     ((i/3 == j/3 ? 0. : 1./(best*r))-smooth);
        } else {
            const double u = std::max(0., r-1.);
            radial = 12.*3.5896738234890435e-6/std::pow(r,14)
                   - 6.*.0035590260803366387/std::pow(r,8)
                   + u*u/r*(3.*.20675558521772397-4.*.58922322243492764*u);
        }
        for (int k=0; k<3; ++k) {
            force[k*n+i] += radial*d[k];
            force[k*n+j] -= radial*d[k];
        }
    }
    return force;
}

void run(const Sites& pos, const Box& box, bool charges, bool grouped) {
    const int n = int(pos.size());
    const char* name = !charges ? "LJ" : grouped ? "HHM" : "atom";
    std::vector<int> contacts(n, 0);
    const auto ref = reference(pos, charges, box, contacts);
    piece_force::tip4p::Workspace work;
    work.setup(n, charges, grouped);
    Device<float3> xyz(n);
    Device<float> db(6);
    Device<U> dst(3*n);
    xyz.upload(pos.data(), n);
    db.upload(box.data(), 6);
    std::vector<U> initial(3*n), result(3*n);
    for (int i=0; i<3*n; ++i) initial[i] = (U(i+1)<<32) + 12345;
    dst.upload(initial.data(), initial.size());
    double peak = 0.;
    for (int pass=1; pass<=2; ++pass) {
        work.run(xyz.p, dst.p, 0, box.data(), db.p);
        check(hipMemcpy(result.data(), dst.p, result.size()*sizeof(U), hipMemcpyDeviceToHost));
        for (int k=0; k<3; ++k) {
            U net = 0;
            for (int i=k*n; i<(k+1)*n; ++i) {
                U raw = result[i]-initial[i];
                net += raw;
                double actual = (raw >> 63 ? -double(0ULL-raw) : double(raw))*0x1p-32/pass;
                double err = std::abs(actual-ref[i]);
                peak = std::max(peak, err);
                // The sparse tolerance covers ten LJ pairs. In a dense
                // cell each additional pair contributes up to half an LSB.
                const double rounding = std::max(0,contacts[i%n]-10)*0x1p-17;
                const double tol = (charges ? .003 : .00008+rounding) + 2e-5*std::abs(ref[i]);
                if (!(err <= tol)) {
                    std::fprintf(stderr, "%s tilt=%g pass=%d index=%d GPU=%.10g CPU=%.10g tol=%g\n",
                                 name, box[3], pass, i, actual, ref[i], tol);
                    throw std::runtime_error("site force mismatch");
                }
            }
            if (net != 0) throw std::runtime_error("nonzero net fixed-point force");
        }
    }
    std::printf("CHECK %-4s tilt=%g n=%d max_abs=%.8g\n", name, box[3], n, peak);
}

struct Random {
    std::uint32_t seed;
    std::uint32_t next() {
        seed=seed*1664525u+1013904223u;
        return seed>>16;
    }
    float signed_unit() { return (int(next())-32768)*0x1p-15f; }
    float unit() { return next()*0x1p-16f; }
};

// Every M site is in the first cell of its layer. The last stress case
// populates an adjacent cell too. Jiggle and shuffle rows independently.
void dense(int n, int layers, std::uint32_t seed) {
    const Box box{6.86f,5.44f,5.41f,-2.29f,0.f,0.f};
    Random rng{seed};
    Sites p,q,o;
    for(int layer=0;layer<layers;++layer) {
        Sites grid;
        for (int z=0;z<6;++z) for (int y=0;y<6;++y) for (int x=0;x<5;++x) {
            float3 r{.197f+.31654f*x+1.90f*layer+.0014f*rng.signed_unit(),
                     .12f+.31421f*y+.0014f*rng.signed_unit(),
                     .137f+.30766f*z+.0014f*rng.signed_unit()};
            grid.push_back(r);
        }
        for (int i=0;i<n;++i) {
            std::swap(grid[i],grid[i+rng.next()%(int(grid.size())-i)]);
            p.push_back(grid[i]);
        }
    }
    for (int j=int(p.size())-1;j>0;--j) std::swap(p[j],p[rng.next()%(j+1)]);
    for(auto r:p) add_water(q,o,box,r,1.f);
    std::printf("DENSE occupancy=%d cells=%d seed=%u\n",n,layers,seed);
    run(q,box,true,true);
    if(n==160 || n==65) {
        run(q,box,true,false);
        run(o,box,false,false);
    }
}

// Independent periodic image enumeration for sparse fixture generation.
// Reject close oxygen contacts and pairs within the CPU cutoff guard.
double nearest(float3 a,float3 b,const Box& box) {
    double best=1e20;
    for(int i=-1;i<=1;++i) for(int j=-1;j<=1;++j) for(int k=-1;k<=1;++k) {
        double x=double(a.x)-b.x-i*box[0]-j*box[3];
        double y=double(a.y)-b.y-j*box[1];
        double z=double(a.z)-b.z-k*box[2];
        best=std::min(best,x*x+y*y+z*z);
    }
    return std::sqrt(best);
}

void sparse(float tilt,std::uint32_t seed) {
    // Four X cells are the smallest supported grouped layout. A point
    // across Y must be shifted in X by the same tilt as its periodic image.
    const Box box{6.86f,5.44f,5.41f,tilt,0.f,0.f};
    Sites q,o;
    Random rng{seed};
    add_water(q,o,box,{.014f,.019f,.012f},-1);
    add_water(q,o,box,{.578f+tilt,box[1]-.068f,box[2]-.223f},1);
    add_water(q,o,box,{box[0]-.171f,box[1]-.342f,2.097f},1);
    add_water(q,o,box,{.551f-tilt,.12f,2.43f},-1);
    for(int attempt=0;attempt<4096 && o.size()<89;++attempt) {
        Sites a,b;
        float3 r{box[0]*rng.unit(),box[1]*rng.unit(),box[2]*rng.unit()};
        add_water(a,b,box,r,rng.next()&1 ? 1.f : -1.f);
        bool ok=true;
        for (auto x:o) {
            double d=nearest(x,b[0],box);
            if (d<.46 || std::abs(d-1.2)<.0002) {ok=false;break;}
        }
        if(!ok) continue;
        for(auto x:q) for(auto y:a) if(std::abs(nearest(x,y,box)-1.2)<.0002) ok=false;
        if(!ok) continue;
        q.insert(q.end(),a.begin(),a.end());
        o.push_back(b[0]);
    }
    if(o.size()!=89) throw std::runtime_error("sparse generation failed");
    std::printf("SPARSE tilt=%g seed=%u\n",tilt,seed);
    run(q,box,true,true);
    run(q,box,true,false);
    run(o,box,false,false);
}
} // namespace

int main(int argc, char**) try {
    for (float xy : {0.f, 1.26f, -1.93f}) {
        Box box{9.5f, 8.5f, 7.5f, xy, 0, 0};
        Sites q, o;
        // The Y seam includes a wrapped H and a nearby molecule across the tilt.
        add_water(q,o,box,{1.52f,.026f,.7f}, 1);
        add_water(q,o,box,{2.24f+xy,box[1]-.31f,.83f},-1);
        // X and Z seams, then two waters in the same cell.
        add_water(q,o,box,{.028f,2.9f,1.f},-1);
        add_water(q,o,box,{box[0]-.37f,2.97f,1.06f},1);
        add_water(q,o,box,{6.1f,1.2f,.03f},1);
        add_water(q,o,box,{6.18f,1.26f,box[2]-.4f},-1);
        add_water(q,o,box,{3.45f,3.42f,3.94f},1);
        add_water(q,o,box,{3.85f,3.67f,4.05f},-1);
        // Switched LJ, outside LJ yet some H contacts inside 1.2, then
        // one isolated water whose only nonzero forces are exclusions.
        add_water(q,o,box,{1.34f,6.1f,4.22f},1);
        add_water(q,o,box,{2.44f,6.1f,4.22f},-1);
        add_water(q,o,box,{5.1f,6.1f,4.22f},1);
        add_water(q,o,box,{6.37f,6.1f,4.22f},-1);
        add_water(q,o,box,{8.12f,4.2f,6.17f},1);
        run(q, box, true, true);
        run(q, box, true, false);
        run(o, box, false, false);
    }
    // Optional dense fixture spans multiple 32-bit mask chunks and makes
    // workers consume both intra-record and inter-record boundaries.
    if (argc>1) {
        Box box{9.5f, 8.5f, 7.5f, 1.26f, 0, 0};
        Sites q, o;
        for (int ix=0; ix<8; ++ix)
            for (int iy=0; iy<4; ++iy)
                for (int iz=0; iz<4; ++iz)
                    add_water(q,o,box,{.1f+.317f*ix, .12f+.318f*iy, .14f+.319f*iz},1);
        run(q, box, true, true);
        run(q, box, true, false);
        run(o, box, false, false);

        // Exercise mask and staging boundaries against the same FP64 oracle.
        for (int count:{1,31,32,33,63,64,65,95,96,97,127,128,129,159,160})
            dense(count,1,0xabc123u+count);
        dense(160,2,0xa0b0c0u);
        std::uint32_t seed=0x1ce002u;
        for(float xy:{0.f,.001f,-.001f,1.716f,-1.714f,3.43f,-3.43f}) sparse(xy,seed++);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
