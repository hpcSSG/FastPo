// Native same-ABI replacement and single-kernel CUDA-event samples. Other
// cuPo kernels stay untouched, including finish and physical exceptions.
#define __cudaLaunchKernel fastpo_base_runtime_launch
#define cuLaunchKernel fastpo_base_driver_launch
#include "../cupo_counts/intercept.cpp"
#undef __cudaLaunchKernel
#undef cuLaunchKernel
#include <vector>
static bool timeOriginal=false;
static bool measureEvents=false;
static std::vector<float> kernelTimes;
using EventCreate=CUresult(*)(CUevent*,unsigned);
using EventRecord=CUresult(*)(CUevent,CUstream);
using EventSync=CUresult(*)(CUevent);
using EventElapsed=CUresult(*)(float*,CUevent,CUevent);
using EventDestroy=CUresult(*)(CUevent);
static void checked(CUresult e){if(e){fprintf(stderr,"[piece] driver error %d\n",int(e));abort();}}
extern "C" int fastpo_piece_debug(int enabled){
    if(!module)return -1;CUdeviceptr ptr;size_t bytes;
    CUresult e=real<Global>("cuModuleGetGlobal_v2")(&ptr,&bytes,module,"fastpo_debug_enabled");if(e||bytes!=4)return e?e:-1;
    return real<CUresult(*)(CUdeviceptr,const void*,size_t)>("cuMemcpyHtoD_v2")(ptr,&enabled,4);
}
extern "C" int fastpo_piece_original(int enabled){timeOriginal=enabled!=0;return 0;}
extern "C" int fastpo_piece_measure_events(int enabled){measureEvents=enabled!=0;return 0;}
extern "C" void fastpo_piece_clear_times(){kernelTimes.clear();}
extern "C" unsigned fastpo_piece_times(float* values,unsigned capacity){unsigned n=kernelTimes.size();if(n<=capacity)std::copy(kernelTimes.begin(),kernelTimes.end(),values);return n;}
extern "C" int __cudaLaunchKernel(CUkernel kernel,dim3 grid,dim3 block,void** args,size_t shared,CUstream stream){
    if(!measureEvents)return fastpo_base_runtime_launch(kernel,grid,block,args,shared,stream);
    const char* name=nullptr;
    if(armed||timeOriginal)checked(real<KernelName>("cuKernelGetName")(&name,kernel));
    bool targetLaunch=name&&std::string(name)==target;
    if(!targetLaunch)return fastpo_base_runtime_launch(kernel,grid,block,args,shared,stream);
    CUevent begin,end;checked(real<EventCreate>("cuEventCreate")(&begin,0));checked(real<EventCreate>("cuEventCreate")(&end,0));
    checked(real<EventRecord>("cuEventRecord")(begin,stream));
    int result=fastpo_base_runtime_launch(kernel,grid,block,args,shared,stream);
    checked(real<EventRecord>("cuEventRecord")(end,stream));checked(real<EventSync>("cuEventSynchronize")(end));
    float ms;checked(real<EventElapsed>("cuEventElapsedTime")(&ms,begin,end));kernelTimes.push_back(ms);
    checked(real<EventDestroy>("cuEventDestroy_v2")(begin));checked(real<EventDestroy>("cuEventDestroy_v2")(end));return result;
}
extern "C" CUresult CUDAAPI cuLaunchKernel(CUfunction f,unsigned gx,unsigned gy,unsigned gz,
 unsigned bx,unsigned by,unsigned bz,unsigned shared,CUstream stream,void** args,void** extra){
    return fastpo_base_driver_launch(f,gx,gy,gz,bx,by,bz,shared,stream,args,extra);
}
