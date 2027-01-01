// Process-local benchmark. Keep the original graph, its arguments and its executable.
// Only change the kernel function and its dynamic shared-memory requirement.
#include <cuda.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <utility>

namespace {
void check(CUresult e, int line) {
    if(e==CUDA_SUCCESS) return;
    const char* s=nullptr;
    cuGetErrorString(e,&s);
    throw std::runtime_error("CUDA line "+std::to_string(line)+" "+(s?s:"unknown"));
}
#define CHECK(x) check((x),__LINE__)
void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class T> T runtime(const char* name){
    void* handle=dlopen("libcudart.so.13",RTLD_NOW|RTLD_NOLOAD);
    void* sym=handle?dlsym(handle,name):nullptr;
    if(!sym){fprintf(stderr,"Missing CUDA runtime entry %s\n",name);abort();}
    return reinterpret_cast<T>(sym);
}
CUgraph graph=nullptr;
CUgraphNode piece=nullptr;
CUgraphExec exec=nullptr;
CUcontext ctx=nullptr;
unsigned long long replays=0;
int captures=0;
bool armed=false;
CUDA_KERNEL_NODE_PARAMS native{};
std::string pieceName;
struct Module {CUmodule mod; CUfunction func; unsigned shared;};
std::vector<Module> modules;
struct Push {
    Push(){require(ctx!=nullptr,"no cuPO force graph");CHECK(cuCtxPushCurrent(ctx));}
    ~Push(){CUcontext unused;cuCtxPopCurrent(&unused);}
};
const char* kernelName(CUDA_KERNEL_NODE_PARAMS& p){
    const char* name=nullptr;
    if(p.func) CHECK(cuFuncGetName(&name,p.func));
    else if(p.kern) CHECK(cuKernelGetName(&name,p.kern));
    return name?name:"";
}
void observe(CUgraph g,CUgraphExec e){
    size_t count=0,edges=0;
    CHECK(cuGraphGetNodes(g,nullptr,&count));
    CHECK(cuGraphGetEdges(g,nullptr,nullptr,&edges));
    std::vector<CUgraphNode> nodes(count);
    CHECK(cuGraphGetNodes(g,nodes.data(),&count));
    std::vector<std::string> names;
    unsigned hit=0;
    for(auto n:nodes){
        CUgraphNodeType type;
        CHECK(cuGraphNodeGetType(n,&type));
        if(type!=CU_GRAPH_NODE_TYPE_KERNEL) continue;
        CUDA_KERNEL_NODE_PARAMS p{};
        CHECK(cuGraphKernelNodeGetParams(n,&p));
        std::string name=kernelName(p);
        names.push_back(name);
        if(name.find("piece_list_forceI7CaEwald") == std::string::npos)continue;
        fprintf(stderr,"[candidate] %s block=%u grid=%u\n",name.c_str(),p.blockDimX,p.gridDimX);
        require(name.find("OrthoLattice")!=std::string::npos,"only orthorhombic CaEwald supported");
        require(p.blockDimX==512&&p.blockDimY==1&&p.blockDimZ==1&&p.gridDimY==1&&p.gridDimZ==1,"unknown piece launch");
        require(p.kernelParams && !p.extra,"unexpected graph parameter encoding");
        graph=g;exec=e;piece=n;native=p;pieceName=name;
        CHECK(cuCtxGetCurrent(&ctx));
        ++hit;
    }
    if(!hit)return;
    require(hit==1 && !captures,"expected one stable force graph");
    captures++;
    fprintf(stderr,"[graph] nodes=%zu edges=%zu grid=%u shared=%u name=%s\n",count,edges,native.gridDimX,native.sharedMemBytes,pieceName.c_str());
    for(auto& name:names)fprintf(stderr,"[node] %.108s\n",name.c_str());
}
#define GUARDED(...) try{__VA_ARGS__}catch(const std::exception& e){fprintf(stderr,"[graph] %s\n",e.what());return -1;}
CUdeviceptr getGlobal(int idx,const char* name,size_t bytes){
    CUdeviceptr d;size_t len;
    CHECK(cuModuleGetGlobal(&d,&len,modules.at(idx).mod,name));require(len==bytes,"bad symbol size");return d;
}
}
extern "C" int cudaGraphInstantiate(CUgraphExec* out,CUgraph g,unsigned long long flags){
    static auto real=runtime<int(*)(CUgraphExec*,CUgraph,unsigned long long)>("cudaGraphInstantiate");
    int r=real(out,g,flags);
    if(!r && armed)try{observe(g,*out);}catch(const std::exception& e){fprintf(stderr,"[graph] %s\n",e.what());captures=-1;}
    return r;
}
extern "C" int cudaGraphLaunch(CUgraphExec e,CUstream stream){
    static auto real=runtime<int(*)(CUgraphExec,CUstream)>("cudaGraphLaunch");
    int r=real(e,stream);if(!r&&e==exec)++replays;return r;
}
extern "C" void pg_arm(){armed=true;}
extern "C" long long pg_replays(){return captures==1?(long long)replays:-1;}
extern "C" const char* pg_name(){return pieceName.c_str();}
extern "C" int pg_info(float* split,int* info){
    GUARDED(
        Push push;
        require(captures==1,"graph capture count mismatch");
        memcpy(split,native.kernelParams[4],8);
        info[0]=native.gridDimX;info[1]=native.sharedMemBytes;
        info[2]=*(int*)native.kernelParams[0];info[3]=*(unsigned char*)native.kernelParams[7];
        info[4]=*(int*)native.kernelParams[8];
        size_t nodes=0,edges=0;
        CHECK(cuGraphGetNodes(graph,nullptr,&nodes));CHECK(cuGraphGetEdges(graph,nullptr,nullptr,&edges));
        info[5]=nodes;info[6]=edges;
        return 0;
    )
}
extern "C" int pg_load(const char* path,const char* name,unsigned shared){
    GUARDED(
        Push push;Module m{};
        CHECK(cuModuleLoad(&m.mod,path));CHECK(cuModuleGetFunction(&m.func,m.mod,name));
        CHECK(cuFuncSetAttribute(m.func,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,shared));
        m.shared=shared;
        int regs=0,local=0; CHECK(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,m.func));
        CHECK(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,m.func));
        fprintf(stderr,"[load] %s shared=%u regs=%d local=%d\n",name,shared,regs,local);
        modules.push_back(m);
        return (int)modules.size()-1;
    )
}
extern "C" int pg_select(int idx){
    GUARDED(
        Push push;CHECK(cuCtxSynchronize());
        require(captures==1,"graph recreated");
        CUDA_KERNEL_NODE_PARAMS p=native;
        if(idx!=-1){
            auto& m=modules.at(idx);p.func=m.func;p.kern=nullptr;p.ctx=nullptr;
            p.sharedMemBytes=m.shared;
        }
        CHECK(cuGraphExecKernelNodeSetParams(exec,piece,&p));
        return 0;
    )
}
extern "C" int pg_debug(int idx,int enable,unsigned long long* previous){
    GUARDED(
        Push push; CHECK(cuCtxSynchronize());
        auto counts=getGlobal(idx,"fastpo_counts",256);
        if(previous) CHECK(cuMemcpyDtoH(previous,counts,256));
        CHECK(cuMemsetD8(counts,0,256));
        CHECK(cuMemcpyHtoD(getGlobal(idx,"fastpo_debug_enabled",4),&enable,4));
        return 0;
    )
}
