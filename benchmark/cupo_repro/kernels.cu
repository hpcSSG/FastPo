// Compile this translation unit to PTX, then JIT both implementations through
// the same driver. Explicit instantiations preserve validation and timed modes.
#include "screen.cuh"
template __global__ void independentScreen<false>(const unsigned*,unsigned*);
template __global__ void independentScreen<true>(const unsigned*,unsigned*);
