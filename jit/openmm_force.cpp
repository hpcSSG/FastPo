// Single-context, mixed-precision OpenMM 8.4 CUDA direct-force adapter.
#include <openmm/cuda/CudaContext.h>
#include <openmm/cuda/CudaPlatform.h>
#include <openmm/common/ContextSelector.h>
#include <openmm/internal/ForceImpl.h>
#include <openmm/internal/ContextImpl.h>
#include <openmm/internal/NonbondedForceImpl.h>
#include <openmm/System.h>
#include <nvrtc.h>
#include <cmath>
#include <cstring>
#include <sstream>
#include <memory>
using namespace OpenMM;

namespace {
void check(CUresult r) {
    if (r!=CUDA_SUCCESS) {
        const char* text=nullptr;
        cuGetErrorString(r,&text);
        throw OpenMMException(std::string("FastPo CUDA: ")+(text?text:"unknown"));
    }
}
struct WaterForce;
struct Direct : public ForceImpl {
    const WaterForce& owner;
    CudaContext* cu=nullptr;
    CUcontext ctx=nullptr;
    CUmodule mod=nullptr,replay=nullptr;
    CUfunction reset,bin,water,mixed,energy,scatter,gather,fp;
    CUfunction rebuild,save;
    CUdeviceptr ref,dirty,list,span;
    float lastBox[3]={};
    CUdeviceptr map,params,ex,box,x,f,cells,rows,status,sizes,members,e;
    std::vector<CUdeviceptr> allocations;
    int mx,my,mz;
    explicit Direct(const WaterForce& force):owner(force){}
    ~Direct() override {
        if(ctx && cuCtxPushCurrent(ctx)==CUDA_SUCCESS){
            for(auto p:allocations)cuMemFree(p);
            if(mod)cuModuleUnload(mod);
            if(replay)cuModuleUnload(replay);
            CUcontext old;cuCtxPopCurrent(&old);
        }
    }
    CUdeviceptr alloc(size_t n,const void* src=nullptr){
        CUdeviceptr p;
        check(cuMemAlloc(&p,n));
        allocations.push_back(p);
        if(src)check(cuMemcpyHtoD(p,src,n));
        return p;
    }
    void initialize(ContextImpl& context) override;
    const Force& getOwner() const override;
    std::map<std::string,double> getDefaultParameters() override{return {};}
    std::vector<std::string> getKernelNames() override{return {};}
    double calcForcesAndEnergy(ContextImpl&,bool,bool,int) override;
};
struct WaterForce : public Force {
    int nw,ns,cap,threads,shared;
    double width,dispersion;
    std::string source,fpSource;
    std::vector<int> order;
    std::vector<float> params;
    std::vector<unsigned> excluded;
    mutable long long calls=0,replays=0,energies=0;
    bool usesPeriodicBoundaryConditions() const override{return true;}
    ForceImpl* createImpl() const override{return new Direct(*this);}
};
const Force& Direct::getOwner() const{return owner;}
CUmodule compile(const std::string& source){
    CUdevice device; int major,minor;
    check(cuCtxGetDevice(&device));
    check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
    check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
    if(major<8)throw OpenMMException("FastPo requires SM80+");
    std::string arch="--gpu-architecture=compute_"+std::to_string(major*10+minor);
    const char* opts[]={arch.c_str(),"--std=c++17"};
    nvrtcProgram prog;
    if(nvrtcCreateProgram(&prog,source.c_str(),"fastpo.cu",0,nullptr,nullptr)!=NVRTC_SUCCESS)
        throw OpenMMException("nvrtcCreateProgram failed");
    if(nvrtcCompileProgram(prog,2,opts)!=NVRTC_SUCCESS){
        size_t n=0;nvrtcGetProgramLogSize(prog,&n);
        std::vector<char> msg(n+1);nvrtcGetProgramLog(prog,msg.data());nvrtcDestroyProgram(&prog);
        throw OpenMMException(msg.data());
    }
    size_t len=0;nvrtcGetPTXSize(prog,&len);
    std::vector<char> ptx(len);
    auto rc=nvrtcGetPTX(prog,ptx.data());nvrtcDestroyProgram(&prog);
    if(rc!=NVRTC_SUCCESS || !len)throw OpenMMException("PTX generation failed");
    CUmodule m;check(cuModuleLoadData(&m,ptx.data()));return m;
}
void Direct::initialize(ContextImpl& context){
    if(context.getPlatform().getName()!="CUDA")throw OpenMMException("FastPo needs CUDA");
    auto& contexts=static_cast<CudaPlatform::PlatformData*>(context.getPlatformData())->contexts;
    if(contexts.size()!=1 || !contexts[0]->getUseMixedPrecision())throw OpenMMException("need one mixed GPU");
    cu=contexts[0];
    ContextSelector selector(*cu);
    ctx=cu->getContext();
    const auto& o=owner;
    int n=3*o.nw+o.ns;
    if(n!=context.getSystem().getNumParticles())throw OpenMMException("atom count mismatch");
    mod=compile(o.source);
    replay=compile(o.fpSource);
    check(cuModuleGetFunction(&reset,mod,"reset_cells"));
    check(cuModuleGetFunction(&bin,mod,"bin_water"));
    check(cuModuleGetFunction(&water,mod,"water_force"));
    check(cuModuleGetFunction(&fp,replay,"water_force"));
    for(auto fn:{water,fp})check(cuFuncSetAttribute(fn,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,o.shared));
    check(cuModuleGetFunction(&mixed,mod,"mixed_force"));
    check(cuModuleGetFunction(&rebuild,mod,"rebuild"));
    check(cuModuleGetFunction(&save,mod,"save_positions"));
    check(cuModuleGetFunction(&energy,mod,"water_energy"));
    check(cuModuleGetFunction(&gather,mod,"gather"));
    check(cuModuleGetFunction(&scatter,mod,"scatter"));
    map=alloc(4*n,o.order.data());params=alloc(12*o.ns,o.params.data());
    ex=alloc(o.excluded.size()*4,o.excluded.data());
    box=alloc(24);x=alloc(12*n);f=alloc(12*n);status=alloc(4);e=alloc(8);
    ref=alloc(12*n);dirty=alloc(4);list=alloc(4096*o.ns);span=alloc(8*o.ns);
    check(cuMemsetD32(ref,0,3*n));
    Vec3 a,b,c;context.getSystem().getDefaultPeriodicBoxVectors(a,b,c);
    mx=int(a[0]/o.width)+2;my=int(b[1]/o.width)+2;mz=int(c[2]/o.width)+2;
    size_t count=size_t(mx)*my*mz;
    cells=alloc(8*count);rows=alloc(48*o.cap*count);
    sizes=alloc(4*count);members=alloc(512*4*count);
}
template<class... A> void launch(CUstream stream,CUfunction fn,int blocks,int threads,int sm,A... args){
    void* p[]={static_cast<void*>(&args)...};
    check(cuLaunchKernel(fn,blocks,1,1,threads,1,1,sm,stream,p,nullptr));
}
double Direct::calcForcesAndEnergy(ContextImpl& context,bool forces,bool wantEnergy,int groups){
    const auto& o=owner;
    if(!(groups&(1u<<o.getForceGroup())))return 0;
    ContextSelector selector(*cu);
    auto st=cu->getCurrentStream();
    Vec3 a,b,c;context.getPeriodicBoxVectors(a,b,c);
    float L[6]={float(a[0]),float(b[1]),float(c[2]),0,0,0};
    int nx=int(L[0]/o.width),ny=int(L[1]/o.width),nz=int(L[2]/o.width);
    if(a[1]||a[2]||b[0]||b[2]||c[0]||c[1]||nx<4||ny<3||nz<3||nx>mx||ny>my||nz>mz)
        throw OpenMMException("FastPo unsupported box");
    int nc=nx*ny*nz,nw=o.nw,ns=o.ns,n=ns+3*nw;
    auto order=cu->getAtomIndexArray().getDevicePointer();
    check(cuMemcpyHtoDAsync(box,L,sizeof(L),st));
    check(cuMemsetD32Async(sizes,0,nc,st));
    check(cuMemsetD32Async(e,0,2,st));
    bool resized=std::memcmp(L,lastBox,sizeof(lastBox))!=0;
    check(cuMemsetD32Async(dirty,resized?1:0,1,st));
    std::memcpy(lastBox,L,sizeof(lastBox));
    launch(st,reset,(nc+255)/256,256,0,nc,cells,status);
    launch(st,gather,(n+255)/256,256,0,n,nw,cu->getPosq().getDevicePointer(),order,map,x,nx,ny,nz,box,sizes,members,status,ref,dirty);
    launch(st,bin,(nw+255)/256,256,0,nw,x,box,nx,ny,nz,rows,cells,status);
    launch(st,rebuild,(ns+3)/4,128,0,nw,ns,nx,ny,nz,box,x,ex,rows,cells,sizes,members,dirty,list,span,status);
    launch(st,save,(n+255)/256,256,0,n,x,ref,dirty);
    auto evaluate=[&](CUfunction fn){
        check(cuMemsetD32Async(f,0,3*n,st));
        if(forces)launch(st,fn,3*nc,o.threads,o.shared,nx,ny,nz,box,rows,cells,f,status);
        launch(st,mixed,(ns+3)/4,128,0,nw,ns,box,x,params,list,span,f,e,int(wantEnergy));
        if(forces)launch(st,scatter,(n+255)/256,256,0,n,cu->getPaddedNumAtoms(),order,map,f,cu->getForce().getDevicePointer(),status);
    };
    auto guard=[&](){
        unsigned code=0;
        check(cuMemcpyDtoHAsync(&code,status,4,st));check(cuStreamSynchronize(st));
        if(code&~8u)throw OpenMMException("FastPo geometry, capacity or force guard "+std::to_string(code));
        return code;
    };
    evaluate(water);
    if(guard()){
        o.replays++;
        check(cuMemsetD32Async(status,0,1,st));check(cuMemsetD32Async(e,0,2,st));
        evaluate(fp);
        guard();
    }
    if(forces)o.calls++;
    if(!wantEnergy)return 0;
    launch(st,energy,(nw+3)/4,128,0,nw,nx,ny,nz,box,x,rows,cells,e);
    double val;
    check(cuMemcpyDtoHAsync(&val,e,8,st));check(cuStreamSynchronize(st));
    if(!std::isfinite(val))throw OpenMMException("nonfinite water energy");
    o.energies++;
    return val+o.dispersion/(a[0]*b[1]*c[2]);
}
}
extern "C" void* fastpo_add(System* s,NonbondedForce* nb,int nw,int ns,int cap,int threads,
        int shared,double width,const char* src,const char* fp,const int* order,const float* params,
        const unsigned* excluded){
    try{
        std::unique_ptr<WaterForce> o(new WaterForce);
        o->nw=nw;o->ns=ns;o->cap=cap;o->threads=threads;o->shared=shared;o->width=width;
        o->source=src;o->fpSource=fp;
        o->order.assign(order,order+nw*3+ns);o->params.assign(params,params+3*ns);
        o->excluded.assign(excluded,excluded+size_t(ns)*((ns+31)/32));
        o->dispersion=nb->getUseDispersionCorrection()?NonbondedForceImpl::calcDispersionCorrection(*s,*nb):0;
        o->setForceGroup(nb->getForceGroup());
        s->addForce(o.get());
        return o.release();
    }catch(...){return nullptr;}
}
extern "C" void fastpo_counts(WaterForce* o,long long* out){
    out[0]=o->calls;out[1]=o->energies;out[2]=o->replays;
}
