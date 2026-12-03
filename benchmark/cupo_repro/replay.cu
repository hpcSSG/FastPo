// Correctness and matched-boundary timings. Vendor body is loaded from a
// separately generated PTX file, never embedded in this independent source.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include <unistd.h>
#include "screen.cuh"
using U64=unsigned long long;
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void dc(CUresult e){if(e!=CUDA_SUCCESS){const char* text=nullptr;cuGetErrorString(e,&text);throw std::runtime_error(text?text:"CUDA driver error");}}
static std::vector<unsigned> read(const char* path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("Input missing");
    size_t size=f.tellg();if(size%4)throw std::runtime_error("Invalid word file");
    std::vector<unsigned> data(size/4);f.seekg(0);f.read(reinterpret_cast<char*>(data.data()),size);
    if(!f)throw std::runtime_error("Truncated input");return data;
}
static unsigned* alloc(size_t words){unsigned* p;ck(cudaMalloc(&p,words*4));ck(cudaMemset(p,0,words*4));return p;}
static CUmodule loadModule(const char* path){
    CUmodule module;char error[32768]={};CUjit_option opts[]={CU_JIT_ERROR_LOG_BUFFER,CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};void* vals[]={error,reinterpret_cast<void*>(sizeof(error))};
    std::ifstream ptx(path,std::ios::binary);if(!ptx)throw std::runtime_error("PTX missing");
    std::string text((std::istreambuf_iterator<char>(ptx)),std::istreambuf_iterator<char>());
    CUresult status=cuModuleLoadDataEx(&module,text.c_str(),2,opts,vals);
    if(status){fprintf(stderr,"JIT %s\n",error);dc(status);}return module;
}
__global__ void validate(const unsigned* own,const unsigned* vendor,const unsigned* expected,
                         const unsigned* snapshots,const unsigned* encoded,size_t words,int blocks,U64* stats){
    U64 local[16]={};
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<words;i+=size_t(gridDim.x)*blockDim.x){
        unsigned a=own[i],b=vendor[i],c=expected[i];int stage=i&1;
        local[stage]+=a!=c;local[2+stage]+=b!=c;
        local[6+stage]+=__popc(a);local[8+stage]+=__popc(b);local[10+stage]+=__popc(c);
        local[12+stage]+=__popc(a^c);local[14+stage]+=__popc(b^c);
    }
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(blocks)*704;i+=size_t(gridDim.x)*blockDim.x){
        size_t row=i/704,word=i%704;
        local[4]+=encoded[i]!=snapshots[row*8128+64+29440/4+word];
    }
    for(size_t row=size_t(blockIdx.x)*blockDim.x+threadIdx.x;row<size_t(blocks);row+=size_t(gridDim.x)*blockDim.x){
        const unsigned* p=snapshots+row*8128;
        float bound=__fmaf_ru(__uint_as_float(p[8]),__uint_as_float(p[13]),1.7359570264816284f);
        unsigned threshold=unsigned(ceilf(__fmul_ru(bound,bound)))+2;
        local[5]+=threshold!=p[12];
    }
    for(int i=0;i<16;i++)if(local[i])atomicAdd(stats+i,local[i]);
}
__global__ void checkSummaries(const unsigned* own,const unsigned* vendor,const unsigned* masks,
                              int blocks,U64* mismatch){
    for(size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;index<size_t(blocks)*736;index+=size_t(gridDim.x)*blockDim.x){
        unsigned result[4]={};
        for(int j=0;j<11;j++){
            unsigned a=masks[index*22+j*2],b=masks[index*22+j*2+1];
            result[0]+=__popc(a);result[1]+=__popc(b);result[2]^=rot(a,3*j);result[3]^=rot(b,3*j);
        }
        for(int k=0;k<4;k++){if(own[index*4+k]!=result[k])atomicAdd(mismatch,1ull);if(vendor[index*4+k]!=result[k])atomicAdd(mismatch+1,1ull);}
    }
}
static float duration(const std::function<void()>& launch,int calls){
    cudaEvent_t start,end;ck(cudaEventCreate(&start));ck(cudaEventCreate(&end));
    ck(cudaEventRecord(start));for(int i=0;i<calls;i++)launch();ck(cudaEventRecord(end));ck(cudaEventSynchronize(end));
    float ms;ck(cudaEventElapsedTime(&ms,start,end));ck(cudaEventDestroy(start));ck(cudaEventDestroy(end));return ms/calls;
}
static void printSamples(const char* name,const std::vector<float>& values){
    printf("\"%s\":[",name);for(size_t i=0;i<values.size();i++)printf("%s%.9g",i?",":"",values[i]);printf("]");
}
static bool externalWork(){
    const char* uuid=getenv("FASTPO_GPU_UUID");if(!uuid||!*uuid)throw std::runtime_error("FASTPO_GPU_UUID is required for timing isolation checks");
    FILE* process=popen("nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader", "r");
    if(!process)throw std::runtime_error("Cannot query GPU processes");
    char line[512];bool busy=false;
    while(fgets(line,sizeof(line),process)){
        std::string value(line);auto comma=value.find(',');
        if(comma!=std::string::npos&&value.substr(0,comma)==uuid){
            int pid=std::stoi(value.substr(comma+1));if(pid!=getpid())busy=true;
        }
    }
    if(pclose(process))throw std::runtime_error("GPU process query failed");return busy;
}
int main(int argc,char** argv){try{
    if(argc!=7){fprintf(stderr,"usage: replay snapshot.bin masks.bin vendor-full.ptx vendor-summary.ptx own.ptx result.json\n");return 2;}
    auto input=read(argv[1]);auto expected=read(argv[2]);
    if(input.size()%8128)throw std::runtime_error("Snapshot layout mismatch");
    int blocks=input.size()/8128;size_t words=size_t(blocks)*736*22;
    if(expected.size()!=words)throw std::runtime_error("Mask layout mismatch");
    for(int b=0;b<blocks;b++){const unsigned* p=input.data()+size_t(b)*8128;if(p[0]>352||p[3]>352||p[4]>384||p[5]!=p[3]+p[4])throw std::runtime_error("Unsupported snapshot");}
    fprintf(stderr,"[replay] input loaded blocks=%d\n",blocks);
    ck(cudaFree(nullptr));unsigned *snap=alloc(input.size()),*gold=alloc(words),*own=alloc(words),*vendor=alloc(words),*encoded=alloc(size_t(blocks)*704);
    ck(cudaMemcpy(snap,input.data(),input.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(gold,expected.data(),words*4,cudaMemcpyHostToDevice));
    input.clear();input.shrink_to_fit();expected.clear();expected.shrink_to_fit();
    fprintf(stderr,"[replay] input uploaded\n");
    CUmodule module=loadModule(argv[3]),summaryModule=loadModule(argv[4]),ownModule=loadModule(argv[5]);
    fprintf(stderr,"[replay] reference JIT loaded\n");
    CUfunction function,summaryFunction,ownFull,ownSummary;
    dc(cuModuleGetFunction(&function,module,"fastpo_vendor_prescreen"));
    dc(cuModuleGetFunction(&summaryFunction,summaryModule,"fastpo_vendor_prescreen"));
    dc(cuModuleGetFunction(&ownFull,ownModule,"_Z17independentScreenILb0EEvPKjPj"));
    dc(cuModuleGetFunction(&ownSummary,ownModule,"_Z17independentScreenILb1EEvPKjPj"));
    int mode=0;void* args[]={&snap,&vendor,&mode};
    void* ownArgs[]={&snap,&own};
    auto launchVendor=[&](){dc(cuLaunchKernel(mode?summaryFunction:function,blocks,1,1,512,1,1,48640,nullptr,args,nullptr));};
    dc(cuLaunchKernel(ownFull,blocks,1,1,512,1,1,48640,nullptr,ownArgs,nullptr));launchVendor();
    independentSource<<<blocks,512>>>(snap,encoded);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    U64* deviceStats;ck(cudaMalloc(&deviceStats,16*sizeof(U64)));ck(cudaMemset(deviceStats,0,16*sizeof(U64)));
    validate<<<528,256>>>(own,vendor,gold,snap,encoded,words,blocks,deviceStats);ck(cudaGetLastError());
    U64 stats[16];ck(cudaMemcpy(stats,deviceStats,sizeof(stats),cudaMemcpyDeviceToHost));
    fprintf(stderr,"validation:");for(auto x:stats)fprintf(stderr," %llu",x);fprintf(stderr,"\n");
    for(int i:{0,1,2,3,4,5,12,13,14,15})if(stats[i])throw std::runtime_error("Mask/encoding mismatch; timing rejected");
    mode=1;ck(cudaMemset(own,0,size_t(blocks)*736*16));ck(cudaMemset(vendor,0,size_t(blocks)*736*16));
    auto launchOwn=[&](){dc(cuLaunchKernel(ownSummary,blocks,1,1,512,1,1,48640,nullptr,ownArgs,nullptr));};
    launchOwn();launchVendor();ck(cudaMemset(deviceStats,0,2*sizeof(U64)));
    checkSummaries<<<528,256>>>(own,vendor,gold,blocks,deviceStats);ck(cudaGetLastError());U64 summaryMismatch[2];ck(cudaMemcpy(summaryMismatch,deviceStats,sizeof(summaryMismatch),cudaMemcpyDeviceToHost));
    if(summaryMismatch[0]||summaryMismatch[1])throw std::runtime_error("Timed summary contract mismatch");
    for(int i=0;i<20;i++){launchOwn();launchVendor();}ck(cudaDeviceSynchronize());
    std::vector<float> ownTimes,vendorTimes,sourceTimes;unsigned rejected=0,waits=0;
    auto deadline=std::chrono::steady_clock::now()+std::chrono::minutes(30);
    for(int round=0;round<7;){
        while(externalWork()){
            if(std::chrono::steady_clock::now()>deadline)throw std::runtime_error("No uncontended timing window before deadline");
            if(waits++%30==0)fprintf(stderr,"[replay] waiting for idle timing window\n");
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        float a,b;if(round&1){b=duration(launchVendor,50);a=duration(launchOwn,50);}else{a=duration(launchOwn,50);b=duration(launchVendor,50);}ownTimes.push_back(a);vendorTimes.push_back(b);
        sourceTimes.push_back(duration([&](){independentSource<<<blocks,512>>>(snap,encoded);ck(cudaGetLastError());},50));
        if(externalWork()){ownTimes.pop_back();vendorTimes.pop_back();sourceTimes.pop_back();rejected++;continue;}
        fprintf(stderr,"[replay] accepted round %d own=%.6f vendor=%.6f ms\n",round,a,b);round++;
    }
    int ownRegs,ownShared,vendorRegs,vendorShared;
    dc(cuFuncGetAttribute(&ownRegs,CU_FUNC_ATTRIBUTE_NUM_REGS,ownSummary));dc(cuFuncGetAttribute(&ownShared,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,ownSummary));
    dc(cuFuncGetAttribute(&vendorRegs,CU_FUNC_ATTRIBUTE_NUM_REGS,summaryFunction));dc(cuFuncGetAttribute(&vendorShared,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,summaryFunction));
    cudaDeviceProp prop;ck(cudaGetDeviceProperties(&prop,0));
    if(!freopen(argv[6],"w",stdout))throw std::runtime_error("Cannot open result");
    printf("{\"blocks\":%d,\"mask_words\":%zu,\"validation\":[",blocks,words);for(int i=0;i<16;i++)printf("%s%llu",i?",":"",stats[i]);
    printf("],\"summary_mismatches\":[%llu,%llu],\"block\":512,\"dynamic_shared_bytes\":48640,\"own_regs\":%d,\"own_static_shared_bytes\":%d,\"vendor_regs\":%d,\"vendor_static_shared_bytes\":%d,\"gpu\":\"%s\",\"gpu_uuid\":\"%s\",\"rejected_rounds\":%u,\"busy_wait_polls\":%u,\"resource_policy\":\"no external compute process observed before/after each accepted timing round; clocks unlocked\",\"calls_per_sample\":50,\"warmup\":20,",summaryMismatch[0],summaryMismatch[1],ownRegs,ownShared,vendorRegs,vendorShared,prop.name,getenv("FASTPO_GPU_UUID"),rejected,waits);
    printSamples("own_ms",ownTimes);printf(",");printSamples("vendor_replay_ms",vendorTimes);printf(",");printSamples("own_source_prepare_ms",sourceTimes);printf("}\n");return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
