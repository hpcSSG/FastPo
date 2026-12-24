#pragma once
#include "kernel.cuh"
#include <cmath>
#include <stdexcept>

namespace piece_force::tip4p {

// The destination accumulates forces in three signed 2^32 planes, carried
// by unsigned words. Q and O workspaces may run on separate HIP streams.
class Workspace {
    using U=unsigned long long;
    static constexpr int maxCells=10000;
    static void check(hipError_t status) {
        if (status!=hipSuccess) throw std::runtime_error(hipGetErrorString(status));
    }
    int n=0;
    detail::Kind kind=detail::water;
    unsigned *cells=nullptr, *force=nullptr;
    void* xyz=nullptr;

    template<detail::Kind K>
    void launch(const float3* coords, hipStream_t stream, const float* box, const float* db) {
        using Plan=detail::Plan<K>;
        using Tile=detail::Tile<K>;
        constexpr float width=Tile::width;
        int3 dims=make_int3(int(box[0]/width),int(box[1]/width),int(box[2]/width));
        if (dims.x<4 || dims.y<3 || dims.z<3 || dims.x>maxCells || dims.y>maxCells ||
            dims.z>maxCells || dims.x*dims.y>maxCells/dims.z || fabsf(box[3])>box[0]*.5f)
            throw std::invalid_argument("unsupported TIP4P box or cell count");
        int count=dims.x*dims.y*dims.z;
        check(hipMemsetAsync(force,0,3*n*sizeof(unsigned),stream));
        check(hipMemsetAsync(cells,0,count*sizeof(unsigned),stream));
        auto rows=static_cast<typename Plan::Row*>(xyz);
        int items=n/Plan::sites;
        detail::bin<K><<<(items+255)/256,256,0,stream>>>(items,coords,db,dims,rows,cells);
        check(hipGetLastError());
        detail::fastpo_piece_force<K><<<count*Tile::blocks,detail::threads,sizeof(Tile),stream>>>(
            n,dims,db,rows,cells,force);
        check(hipGetLastError());
    }
public:
    Workspace()=default;
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
    ~Workspace() { hipFree(force); hipFree(cells); hipFree(xyz); }

    void setup(int sz, bool isQ, bool useMolecules=true) {
        if (n || sz<=0 || sz>3*(1<<22) || (isQ && sz%3))
            throw std::invalid_argument("invalid TIP4P group or repeated setup");
        n=sz;
        kind=!isQ ? detail::oxygen : useMolecules ? detail::water : detail::atom;
        size_t bytes=kind==detail::water ? detail::Plan<detail::water>::cap*sizeof(detail::Water)
                    : kind==detail::oxygen ? detail::Plan<detail::oxygen>::cap*sizeof(float4)
                    : detail::Plan<detail::atom>::cap*sizeof(float4);
        check(hipMalloc(&xyz,maxCells*bytes));
        check(hipMalloc(reinterpret_cast<void**>(&cells),maxCells*sizeof(unsigned)));
        check(hipMalloc(reinterpret_cast<void**>(&force),3*n*sizeof(unsigned)));
    }
    const unsigned* fixedForce() const { return force; }
    void run(const float3* coords, U* dst, hipStream_t stream, const float* box, const float* db) {
        if (!n || !coords || !dst || !box || !db || box[4]!=0 || box[5]!=0)
            throw std::invalid_argument("TIP4P requires a diagonal or XY-tilted box");
        switch (kind) {
        case detail::water: launch<detail::water>(coords,stream,box,db); break;
        case detail::oxygen: launch<detail::oxygen>(coords,stream,box,db); break;
        case detail::atom: launch<detail::atom>(coords,stream,box,db); break;
        }
        detail::add<<<(3*n+255)/256,256,0,stream>>>(3*n,reinterpret_cast<const int*>(force),dst);
        check(hipGetLastError());
    }
};
} // namespace piece_force::tip4p
