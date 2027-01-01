#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <string>
#include <mutex>

static FILE* out;
static std::mutex guard;
static void check(CUptiResult code){
    if (code!=CUPTI_SUCCESS){const char *s=nullptr;cuptiGetResultString(code,&s);fprintf(stderr,"CUPTI error: %s\n",s);abort();}
}
static void CUPTIAPI request(uint8_t** ptr,size_t* bytes,size_t* n){
    *bytes=4*1024*1024;*ptr=(uint8_t*)malloc(*bytes);*n=0;
}
static void CUPTIAPI record(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t size,size_t valid){
    std::lock_guard<std::mutex> lock(guard);
    CUpti_Activity* r=nullptr;
    while(valid){
        auto code=cuptiActivityGetNextRecord(buf,valid,&r);
        if(code==CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(code);
        if(r->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL){
            auto k=(CUpti_ActivityKernel9*)r;
            int status;
            char *name=abi::__cxa_demangle(k->name,nullptr,nullptr,&status);
            std::string s=status==0?name:k->name;
            free(name);
            fprintf(out,"%lu,%lu,%u,kernel,\"%s\",0,%u,%lu\n",k->start,k->end,k->streamId,s.c_str(),k->graphId,k->graphNodeId);
        }else if(r->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
            auto k=(CUpti_ActivityMemcpy5*)r;
            fprintf(out,"%lu,%lu,%u,copy,%u,%lu\n",k->start,k->end,k->streamId,k->copyKind,k->bytes);
        }else if(r->kind==CUPTI_ACTIVITY_KIND_MEMSET){
            auto k=(CUpti_ActivityMemset4*)r;
            fprintf(out,"%lu,%lu,%u,memset,memset,%lu\n",k->start,k->end,k->streamId,k->bytes);
        }
    }
    size_t lost=0;
    check(cuptiActivityGetNumDroppedRecords(ctx,stream,&lost));
    if(lost){fprintf(stderr,"Dropped %zu records\n",lost);abort();}
    fflush(out);
    free(buf);
}
static void finish(){
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    fflush(out);
}
extern "C" int InitializeInjection(){
    out=fopen("events.csv","w");
    if(!out) abort();
    fprintf(out,"start_ns,end_ns,stream,kind,name,bytes,graph,node\n");
    check(cuptiActivityRegisterCallbacks(request,record));
    for(auto kind:{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET}) check(cuptiActivityEnable(kind));
    return 1;
}
extern "C" uint64_t stamp(){uint64_t t;check(cuptiGetTimestamp(&t));return t;}
extern "C" void flushTrace(){finish();}
