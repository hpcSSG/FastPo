// Reuse the exact-symbol, context-checked diagnostic launch hook. This layer
// validates capture grid capacity and supplies separately allocated output.
#define __cudaLaunchKernel fastpo_base_runtime_launch
#define cuLaunchKernel fastpo_base_driver_launch
#include "../cupo_counts/intercept.cpp"
#undef __cudaLaunchKernel
#undef cuLaunchKernel
#include <vector>

static unsigned captureBlocks=0;
static CUdeviceptr snapshotBuffer=0,maskBuffer=0,statusBuffer=0;
static size_t snapshotBytes=0,maskBytes=0;
using Alloc=CUresult(*)(CUdeviceptr*,size_t);
using HtoD=CUresult(*)(CUdeviceptr,const void*,size_t);

extern "C" int fastpo_repro_allocate(unsigned blocks) {
    if(!module||!armed||captureBlocks||!blocks)return -1;
    captureBlocks=blocks;snapshotBytes=size_t(blocks)*8128*4;maskBytes=size_t(blocks)*736*11*8;
    CUresult e=real<Alloc>("cuMemAlloc_v2")(&snapshotBuffer,snapshotBytes);if(e)return e;
    e=real<Alloc>("cuMemAlloc_v2")(&maskBuffer,maskBytes);if(e)return e;
    for(auto item:{std::make_pair("fastpo_snapshot_ptr",snapshotBuffer),std::make_pair("fastpo_masks_ptr",maskBuffer)}) {
        CUdeviceptr global=0;size_t bytes=0;
        e=real<Global>("cuModuleGetGlobal_v2")(&global,&bytes,module,item.first);if(e||bytes!=8)return e?e:-1;
        e=real<HtoD>("cuMemcpyHtoD_v2")(global,&item.second,8);if(e)return e;
    }
    size_t bytes=0;e=real<Global>("cuModuleGetGlobal_v2")(&statusBuffer,&bytes,module,"fastpo_status");if(e||bytes!=32)return e?e:-1;
    e=real<Clear>("cuMemsetD8_v2")(snapshotBuffer,0,snapshotBytes);if(e)return e;
    e=real<Clear>("cuMemsetD8_v2")(maskBuffer,0,maskBytes);if(e)return e;
    return real<Clear>("cuMemsetD8_v2")(statusBuffer,0,32);
}
extern "C" int fastpo_repro_status(unsigned long long* output) {
    CUresult e=real<Sync>("cuCtxSynchronize")();if(e)return e;
    return real<Copy>("cuMemcpyDtoH_v2")(output,statusBuffer,32);
}
extern "C" int fastpo_repro_save(int which,const char* path) {
    CUresult e=real<Sync>("cuCtxSynchronize")();if(e)return e;
    CUdeviceptr source=which?maskBuffer:snapshotBuffer;size_t bytes=which?maskBytes:snapshotBytes;
    std::ofstream out(path,std::ios::binary);if(!out)return -1;
    std::vector<char> chunk(8*1024*1024);
    for(size_t offset=0;offset<bytes;offset+=chunk.size()) {
        size_t size=std::min(chunk.size(),bytes-offset);
        e=real<Copy>("cuMemcpyDtoH_v2")(chunk.data(),source+offset,size);if(e)return e;
        out.write(chunk.data(),size);if(!out)return -1;
    }
    return 0;
}
static void checkGrid(const char* name,unsigned gx,unsigned gy,unsigned gz) {
    if(armed&&name&&std::string(name)==target && (gx!=captureBlocks||gy!=1||gz!=1)) {
        fprintf(stderr,"[repro] grid mismatch %u,%u,%u capacity=%u\n",gx,gy,gz,captureBlocks);abort();
    }
}
extern "C" int __cudaLaunchKernel(CUkernel kernel,dim3 grid,dim3 block,void** args,size_t shared,CUstream stream) {
    if(armed) {const char* name=nullptr;if(real<KernelName>("cuKernelGetName")(&name,kernel))abort();checkGrid(name,grid.x,grid.y,grid.z);}
    return fastpo_base_runtime_launch(kernel,grid,block,args,shared,stream);
}
extern "C" CUresult CUDAAPI cuLaunchKernel(CUfunction f,unsigned gx,unsigned gy,unsigned gz,
 unsigned bx,unsigned by,unsigned bz,unsigned shared,CUstream stream,void** args,void** extra) {
    if(armed){const char* name=nullptr;if(real<Name>("cuFuncGetName")(&name,f))abort();checkGrid(name,gx,gy,gz);}
    return fastpo_base_driver_launch(f,gx,gy,gz,bx,by,bz,shared,stream,args,extra);
}
