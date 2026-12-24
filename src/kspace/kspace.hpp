#pragma once
#include <cuda_runtime.h>
#include <memory>

namespace fastpo {
// Force-only single-GPU reciprocal solver for the 1.2 nm TIP4P/Ice Prolate split.
// Owns the cuFFT plans and scratch memory. Use one stream per workspace and
// synchronize it before destruction. All array arguments are device pointers.
// Positions/box: nm; charges: elementary charges; force: kJ/(mol nm).
class KSpace {
public:
    KSpace(int nx, int ny, int nz, int order=4);
    ~KSpace();
    KSpace(const KSpace&)=delete;
    KSpace& operator=(const KSpace&)=delete;

    // [ax, by, cz, bx, cx, cy], positive diagonal. Call before initial use
    // and after each change of box. Mesh and box must resolve the split.
    void refresh(const float* box, cudaStream_t stream);
    void spread(int n, const float3* xyz, const float* charge, cudaStream_t stream);
    // Borrowed device pointer for diagnostics between spread() and convolve().
    const float* charge_grid() const;
    void convolve(cudaStream_t stream);
    // ADD to a signed 2^32 fixed-point SoA force in the original atom order.
    void gather(int n, const float3* xyz, const float* charge, unsigned long long* force,
                int stride, cudaStream_t stream);
    void execute(int n, const float3* xyz, const float* charge, unsigned long long* force,
                 int stride, cudaStream_t stream);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
