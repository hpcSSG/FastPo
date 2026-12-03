// Diagnostic-only launch replacement for one exact cuPo symbol.
// The installed library is never edited. All non-target launches pass through.
#include <cuda.h>
#include <vector_types.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>



static const char* target="_ZN18ca_piece_352_force16piece_list_forceI7CaEwald6DsGeomIN4cupo12OrthoLatticeEELi0ELi64EEEviPKfPK6float4PKN13CaPieceTraitsIT_E6SourceENSC_5SplitEPKjPNSD_5ForceEbi";
static std::atomic<int> armed{0};
static std::atomic<unsigned long long> matches{0},observed{0};
static CUmodule module=nullptr;static CUfunction replacement=nullptr;
static CUdeviceptr counters=0;static size_t counterBytes=0;static CUcontext owner=nullptr;
static thread_local bool nested=false;

template<class T> T real(const char* name) {
    void* p=dlsym(RTLD_NEXT,name);
    if(!p && (std::string(name).find("__cudaLaunchKernel")==0 || std::string(name).find("cudaGraph")==0)) {
        // libcupo is loaded RTLD_LOCAL by ctypes, so its libcudart dependency
        // need not appear in the preload object's RTLD_NEXT lookup scope.
        const char* path=getenv("CUPO_COUNT_CUDART");
        void* h=dlopen(path?path:"libcudart.so.13",RTLD_NOW|RTLD_NOLOAD);
        if(h)p=dlsym(h,name);
    }
    if(!p){fprintf(stderr,"[counts] missing driver symbol %s\n",name);abort();}
    return reinterpret_cast<T>(p);
}

using Launch=CUresult(*)(CUfunction,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,CUstream,void**,void**);
using Name=CUresult(*)(const char**,CUfunction);
using Context=CUresult(*)(CUcontext*);
using Sync=CUresult(*)();
using Load=CUresult(*)(CUmodule*,const void*,unsigned,CUjit_option*,void**);
using Function=CUresult(*)(CUfunction*,CUmodule,const char*);
using Global=CUresult(*)(CUdeviceptr*,size_t*,CUmodule,const char*);
using Copy=CUresult(*)(void*,CUdeviceptr,size_t);
using Clear=CUresult(*)(CUdeviceptr,unsigned char,size_t);
using Attr=CUresult(*)(int*,CUfunction_attribute,CUfunction);
using RuntimeLaunch=int(*)(CUkernel,dim3,dim3,void**,size_t,CUstream);
using KernelName=CUresult(*)(const char**,CUkernel);

static CUresult prepare() {
    CUcontext current=nullptr;CUresult e=real<Context>("cuCtxGetCurrent")(&current);if(e!=CUDA_SUCCESS)return e;
    if(module)return current==owner?CUDA_SUCCESS:CUDA_ERROR_INVALID_CONTEXT;
    const char* path=getenv("CUPO_COUNT_PTX");if(!path)return CUDA_ERROR_INVALID_VALUE;
    std::ifstream f(path,std::ios::binary);if(!f)return CUDA_ERROR_FILE_NOT_FOUND;
    std::string text((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
    char error[16384]={},info[16384]={};
    CUjit_option options[]={CU_JIT_ERROR_LOG_BUFFER,CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,CU_JIT_INFO_LOG_BUFFER,CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,CU_JIT_LOG_VERBOSE};
    void* values[]={error,reinterpret_cast<void*>(sizeof(error)),info,reinterpret_cast<void*>(sizeof(info)),reinterpret_cast<void*>(1)};
    e=real<Load>("cuModuleLoadDataEx")(&module,text.c_str(),5,options,values);
    fprintf(stderr,"[counts] JIT result=%d file=%s error=%s info=%s\n",int(e),path,error,info);
    if(e!=CUDA_SUCCESS){module=nullptr;return e;}
    owner=current;
    e=real<Function>("cuModuleGetFunction")(&replacement,module,target);if(e!=CUDA_SUCCESS)return e;
    e=real<Global>("cuModuleGetGlobal_v2")(&counters,&counterBytes,module,"fastpo_counts");if(e!=CUDA_SUCCESS)return e;
    if(counterBytes!=32*8)return CUDA_ERROR_INVALID_VALUE;
    e=real<Clear>("cuMemsetD8_v2")(counters,0,counterBytes);if(e!=CUDA_SUCCESS)return e;
    for(auto attribute:{CU_FUNC_ATTRIBUTE_NUM_REGS,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK}) {
        int value=-1;e=real<Attr>("cuFuncGetAttribute")(&value,attribute,replacement);if(e!=CUDA_SUCCESS)return e;
        fprintf(stderr,"[counts] replacement attribute %d=%d\n",int(attribute),value);
    }
    return CUDA_SUCCESS;
}

extern "C" int fastpo_count_arm(int value) {
    if(value && armed.load())return -1;
    if(value) {matches=0;observed=0;CUresult e=prepare();if(e!=CUDA_SUCCESS)return int(e);}
    armed=value;return 0;
}
extern "C" int fastpo_count_reset() {
    if(!module)return -1;
    CUcontext current=nullptr;CUresult e=real<Context>("cuCtxGetCurrent")(&current);
    if(e!=CUDA_SUCCESS||current!=owner)return CUDA_ERROR_INVALID_CONTEXT;
    e=real<Sync>("cuCtxSynchronize")();if(e!=CUDA_SUCCESS)return int(e);
    matches=0;observed=0;return int(real<Clear>("cuMemsetD8_v2")(counters,0,counterBytes));
}
extern "C" unsigned long long fastpo_count_matches(){return matches.load();}
extern "C" unsigned long long fastpo_count_observed(){return observed.load();}
extern "C" int fastpo_count_read(unsigned long long* values,unsigned n) {
    if(!module||n>32)return -1;
    CUcontext current=nullptr;CUresult e=real<Context>("cuCtxGetCurrent")(&current);
    if(e!=CUDA_SUCCESS||current!=owner)return CUDA_ERROR_INVALID_CONTEXT;
    e=real<Sync>("cuCtxSynchronize")();if(e!=CUDA_SUCCESS)return int(e);
    return int(real<Copy>("cuMemcpyDtoH_v2")(values,counters,n*8));
}

extern "C" CUresult CUDAAPI cuLaunchKernel(CUfunction f,unsigned gx,unsigned gy,unsigned gz,
        unsigned bx,unsigned by,unsigned bz,unsigned shared,CUstream stream,void** params,void** extra) {
    auto launch=real<Launch>("cuLaunchKernel");
    if(!armed.load()||nested)return launch(f,gx,gy,gz,bx,by,bz,shared,stream,params,extra);
    nested=true;observed++;
    const char* name=nullptr;CUresult e=real<Name>("cuFuncGetName")(&name,f);
    if(e!=CUDA_SUCCESS){nested=false;return e;}
    if(name&&std::string(name)==target) {
        e=prepare();
        if(e==CUDA_SUCCESS && (bx!=512||by!=1||bz!=1||gy!=1||gz!=1))e=CUDA_ERROR_INVALID_VALUE;
        if(e==CUDA_SUCCESS)e=launch(replacement,gx,gy,gz,bx,by,bz,shared,stream,params,extra);
        auto sequence=matches.fetch_add(1)+1;
        fprintf(stderr,"[counts] matched sequence=%llu context=%p grid=%u,%u,%u block=%u,%u,%u shared=%u stream=%p result=%d name=%s\n",sequence,(void*)owner,gx,gy,gz,bx,by,bz,shared,(void*)stream,int(e),name);
    } else {
        if(name&&std::string(name).find("piece_list_force")!=std::string::npos)
            fprintf(stderr,"[counts] UNMATCHED piece function %s\n",name);
        e=launch(f,gx,gy,gz,bx,by,bz,shared,stream,params,extra);
    }
    nested=false;return e;
}

// CUDA12+ compiler stubs use CUkernel, not a host function pointer. This is the
// actual imported launch ABI in libcupo.so.13; cuKernelGetName preserves identity.
extern "C" int __cudaLaunchKernel(CUkernel kernel,dim3 grid,dim3 block,void** args,size_t shared,CUstream stream) {
    auto launch=real<RuntimeLaunch>("__cudaLaunchKernel");
    if(!armed.load()||nested)return launch(kernel,grid,block,args,shared,stream);
    nested=true;observed++;
    const char* name=nullptr;CUresult e=real<KernelName>("cuKernelGetName")(&name,kernel);
    if(e!=CUDA_SUCCESS){fprintf(stderr,"[counts] cuKernelGetName failed%d\n",int(e));abort();}
    int status=0;
    if(name&&std::string(name)==target) {
        e=prepare();
        if(e==CUDA_SUCCESS&&(block.x!=512||block.y!=1||block.z!=1||grid.y!=1||grid.z!=1||shared>0xffffffffu))e=CUDA_ERROR_INVALID_VALUE;
        if(e==CUDA_SUCCESS)e=real<Launch>("cuLaunchKernel")(replacement,grid.x,grid.y,grid.z,block.x,block.y,block.z,unsigned(shared),stream,args,nullptr);
        auto sequence=matches.fetch_add(1)+1;
        fprintf(stderr,"[counts] runtime matched sequence=%llu context=%p grid=%u,%u,%u block=%u,%u,%u shared=%zu stream=%p result=%d name=%s\n",sequence,(void*)owner,grid.x,grid.y,grid.z,block.x,block.y,block.z,shared,(void*)stream,int(e),name);
        if(e!=CUDA_SUCCESS)abort();
    } else {
        if(name&&std::string(name).find("piece_list_force")!=std::string::npos)fprintf(stderr,"[counts] UNMATCHED runtime piece %s\n",name);
        status=launch(kernel,grid,block,args,shared,stream);
    }
    nested=false;return status;
}
