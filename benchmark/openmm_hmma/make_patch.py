"""Patch OpenMM 8.4 + openmm_optimization/openmm.patch; unknown anchors fail closed."""
import argparse
import difflib
import math
from pathlib import Path


def threshold(cutoff):
    if not 1.e-6 <= cutoff <= 1.e6:
        raise ValueError('Unsupported cutoff')
    scale = math.ldexp(1., 7-math.floor(math.log2(cutoff)))
    radius = math.nextafter(cutoff*(1+2**-15), math.inf)
    bound = math.nextafter(math.nextafter(scale*radius, math.inf)+1.7359570264816284, math.inf)
    return scale, math.ceil(math.nextafter(bound*bound, math.inf))+4


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unexpected source anchor: '+old[:90])
    return text.replace(old, new, 1)


def transform(cpp, cu):
    helper = (Path(__file__).parent/'screen.cuh').read_text()
    cu = '#ifdef FASTPO_SCREEN_MODE\n'+helper+'\n#endif\n'+cu
    cu = once(cu, '    __shared__ int atomIndices[THREAD_BLOCK_SIZE];', '''    __shared__ int atomIndices[THREAD_BLOCK_SIZE];
#if FASTPO_SCREEN_MODE == 2
    __shared__ unsigned fastpoSources[WARPS_PER_GROUP*64];
#endif''')
    begin = cu.index('            if (singlePeriodicCopy) {')
    end = cu.index('            else\n#endif', begin)
    section = cu[begin:end]
    section = once(section, '''                unsigned int tj = tgx;
                for (j = 0; j < TILE_SIZE; j++) {''', '''#ifdef FASTPO_SCREEN_MODE
                unsigned* fastpoShared=0;
#if FASTPO_SCREEN_MODE == 2
                fastpoShared=fastpoSources+(threadIdx.x/32)*64;
#endif
                unsigned fastpoMask=fastpoScreenMask(posq1,shflPosq,blockCenterX,
                    atom1<NUM_ATOMS,atomIndices[threadIdx.x]<NUM_ATOMS,
                    FASTPO_SCREEN_SCALE,FASTPO_SCREEN_K,fastpoShared,FASTPO_SCREEN_MODE);
                // Rotate row masks into loop-offset coordinates; skip only uniform empty steps.
                unsigned fastpoOffsets=(fastpoMask>>tgx)|(fastpoMask<<((32-tgx)&31));
                for(int k=1;k<32;k*=2) fastpoOffsets|=__shfl_xor_sync(0xffffffffu,fastpoOffsets,k);
                unsigned fastpoFirst=fastpoOffsets ? __ffs(fastpoOffsets)-1 : 32;
                unsigned fastpoStep=fastpoFirst&31;
                if(fastpoStep) { FASTPO_SHUFFLE_WARP_DATA }
                unsigned int tj=(tgx+fastpoFirst)&31;
                for(j=fastpoFirst;j<TILE_SIZE;) {
                    if(fastpoMask&(1u<<tj)) {
#else
                unsigned int tj = tgx;
                for (j = 0; j < TILE_SIZE; j++) {
#endif''')
    section = once(section, '''                    SHUFFLE_WARP_DATA
                    tj = (tj + 1) & (TILE_SIZE - 1);''', '''#ifdef FASTPO_SCREEN_MODE
                    }
                    fastpoOffsets &= ~(1u<<j);
                    unsigned fastpoNext=fastpoOffsets ? __ffs(fastpoOffsets)-1 : 32;
                    fastpoStep=fastpoNext-j;
                    FASTPO_SHUFFLE_WARP_DATA
                    tj=(tj+fastpoStep)&31;
                    j=fastpoNext;
#else
                    SHUFFLE_WARP_DATA
                    tj = (tj + 1) & (TILE_SIZE - 1);
#endif''')
    cu = cu[:begin]+section+cu[end:]
    anchor = '    replacements["SHUFFLE_WARP_DATA"] = shuffleWarpData.str();'
    cpp = once(cpp, anchor, anchor+'''
    string fastpoShuffle=shuffleWarpData.str();
    size_t fastpoAt=0;
    while ((fastpoAt=fastpoShuffle.find("tgx+1",fastpoAt)) != string::npos) {
        fastpoShuffle.replace(fastpoAt,5,"tgx+fastpoStep");
        fastpoAt+=14;
    }
    replacements["FASTPO_SHUFFLE_WARP_DATA"]=fastpoShuffle;
''')
    cpp = '#include <cmath>\n#include <limits>\n'+cpp
    anchor = '    CUmodule program = context.createModule(CudaKernelSources::vectorOps+context.replaceStrings(kernelSource, replacements), defines);'
    cpp = once(cpp, anchor, '''    const char* fastpoScreen=std::getenv("FASTPO_FORCE_PREFILTER");
    if(fastpoScreen != NULL && string(fastpoScreen)!="off") {
        string value(fastpoScreen);
        if(value!="scalar" && value!="hmma")
            throw OpenMMException("FASTPO_FORCE_PREFILTER must be off, scalar, or hmma");
        if(context.getUseDoublePrecision() || context.getComputeCapability()<8.0 ||
                !useCutoff || !usePeriodic || !useNeighborList)
            throw OpenMMException("Prefilter requires single/mixed precision, SM80+, periodic cutoff neighbor list");
        if(!(maxCutoff>=1.e-6 && maxCutoff<=1.e6))
            throw OpenMMException("Prefilter cutoff outside [1e-6,1e6]");
        double scale=std::ldexp(1.0,7-std::ilogb(maxCutoff));
        double inf=std::numeric_limits<double>::infinity();
        double radius=std::nextafter(maxCutoff*(1.0+std::ldexp(1.0,-15)),inf);
        double bound=std::nextafter(std::nextafter(scale*radius,inf)+1.7359570264816284,inf);
        int K=(int)std::ceil(std::nextafter(bound*bound,inf))+4;
        defines["FASTPO_SCREEN_MODE"]=(value=="hmma"?"2":"1");
        defines["FASTPO_SCREEN_SCALE"]=context.doubleToString(scale);
        defines["FASTPO_SCREEN_K"]=context.intToString(K);
    }
'''+anchor)
    from .instrument import transform as instrument
    cpp,cu=instrument(cpp, cu, once)
    from .compact import transform as compact
    return compact(cpp,cu,once)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    root = Path(a.source)
    names = ['platforms/cuda/src/CudaNonbondedUtilities.cpp', 'platforms/cuda/src/kernels/nonbonded.cu']
    originals = [(root/n).read_text() for n in names]
    changed = transform(*originals)
    patch = ''
    for n, old, new in zip(names, originals, changed):
        patch += ''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile='a/'+n, tofile='b/'+n))
        if a.apply:
            (root/n).write_text(new)
    Path(a.output).write_bytes(patch.encode('utf-8'))


if __name__ == '__main__':
    main()
