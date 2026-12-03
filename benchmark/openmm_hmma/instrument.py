"""Compile-out diagnostic instrumentation for the already transformed OpenMM source."""
from pathlib import Path


def transform(cpp, cu, once):
    cu = (Path(__file__).parent/'counts.cuh').read_text()+'\n'+cu
    cu = once(cu, ' if(!__all_sync(full,safe)) return full;', ''' if(!__all_sync(full,safe)) {
#ifdef FASTPO_SCREEN_STATS
  if(lane==0) atomicAdd(&fastpoCounters[12],1ull);
#endif
  return full;
 }''')
    anchor = '#ifdef USE_PERIODIC\n            if (singlePeriodicCopy) {'
    cu = once(cu, anchor, '''#ifdef FASTPO_SCREEN_STATS
            if(tgx==0) atomicAdd(&fastpoCounters[0],1ull);
#endif
'''+anchor)
    anchor = '                unsigned fastpoFirst=fastpoOffsets ? __ffs(fastpoOffsets)-1 : 32;'
    cu = once(cu, anchor, '''#ifdef FASTPO_SCREEN_STATS
                fpCountTile(posq1,shflPosq,atom1<NUM_ATOMS,atomIndices[threadIdx.x]<NUM_ATOMS,fastpoMask,fastpoOffsets);
                unsigned fastpoActualSteps=0;
#endif
'''+anchor)
    anchor = '''                for(j=fastpoFirst;j<TILE_SIZE;) {
                    if(fastpoMask&(1u<<tj)) {'''
    cu = once(cu, anchor, '''                for(j=fastpoFirst;j<TILE_SIZE;) {
#ifdef FASTPO_SCREEN_STATS
                    fastpoActualSteps++;
#endif
                    if(fastpoMask&(1u<<tj)) {''')
    begin = cu.index('            if (singlePeriodicCopy) {')
    end = cu.index('            else\n#endif', begin)
    section = cu[begin:end]
    section = once(section, '''                }
            }
''', '''                }
#ifdef FASTPO_SCREEN_STATS
                if(tgx==0) atomicAdd(&fastpoCounters[10],(unsigned long long)fastpoActualSteps);
#endif
            }
''')
    cu = cu[:begin]+section+cu[end:]
    cpp = '#include <fstream>\n'+cpp
    anchor = '    CUmodule program = context.createModule(CudaKernelSources::vectorOps+context.replaceStrings(kernelSource, replacements), defines);'
    cpp = once(cpp, anchor, '''    if(std::getenv("FASTPO_FORCE_PREFILTER_STATS") != NULL) {
        if(defines.find("FASTPO_SCREEN_MODE")==defines.end())
            throw OpenMMException("Prefilter stats require scalar or hmma mode at kernel creation");
        defines["FASTPO_SCREEN_STATS"]="1";
        defines["FASTPO_STATS_CUTOFF_SQUARED"]=context.doubleToString(maxCutoff*maxCutoff);
    }
'''+anchor)
    anchor = '        context.executeKernel(kernel, &forceArgs[0], numForceThreadBlocks*forceThreadBlockSize, forceThreadBlockSize);'
    cpp = once(cpp, anchor, '''        // Diagnostic mode synchronizes and exports counts; never use its durations for timing.
        const char* fastpoCountPath=std::getenv("FASTPO_FORCE_PREFILTER_STATS");
        CUdeviceptr fastpoCountPointer=0;
        unsigned long long fastpoHostCounts[14];
        if(fastpoCountPath != NULL) {
            CUmodule fastpoCountModule;
            size_t fastpoCountBytes=0;
            if(cuFuncGetModule(&fastpoCountModule,kernel)!=CUDA_SUCCESS ||
               cuModuleGetGlobal(&fastpoCountPointer,&fastpoCountBytes,fastpoCountModule,"fastpoCounters")!=CUDA_SUCCESS ||
               fastpoCountBytes!=sizeof(fastpoHostCounts) ||
               cuMemsetD8Async(fastpoCountPointer,0,fastpoCountBytes,context.getCurrentStream())!=CUDA_SUCCESS)
                throw OpenMMException("Cannot initialize diagnostic prefilter counters");
        }
'''+anchor+'''
        if(fastpoCountPath != NULL) {
            if(cuStreamSynchronize(context.getCurrentStream())!=CUDA_SUCCESS ||
               cuMemcpyDtoH(fastpoHostCounts,fastpoCountPointer,sizeof(fastpoHostCounts))!=CUDA_SUCCESS)
                throw OpenMMException("Cannot read diagnostic prefilter counters");
            std::ofstream fastpoCountFile(fastpoCountPath,std::ios::app);
            if(!fastpoCountFile) throw OpenMMException("Cannot open prefilter count output");
            fastpoCountFile << "{\\\"include_forces\\\":" << (includeForces?"true":"false")
                            << ",\\\"include_energy\\\":" << (includeEnergy?"true":"false") << ",\\\"counts\\\":[";
            for(int index=0;index<14;index++) {
                if(index) fastpoCountFile << ",";
                fastpoCountFile << fastpoHostCounts[index];
            }
            fastpoCountFile << "]}\\n";
            fastpoCountFile.close();
            if(!fastpoCountFile) throw OpenMMException("Cannot write prefilter count output");
        }
''')
    return cpp, cu
