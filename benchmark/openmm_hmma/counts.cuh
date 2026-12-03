// Diagnostic counters only. This source is compiled out of normal force kernels.
#ifdef FASTPO_SCREEN_STATS
extern "C" __device__ unsigned long long fastpoCounters[14];
__device__ __forceinline__ int fpCountSum(int value) {
    for(int d=16;d;d>>=1) value+=__shfl_down_sync(0xffffffffu,value,d);
    return value;
}
__device__ __forceinline__ void fpCountTile(float4 a,float4 b,bool va,bool vb,unsigned mask,unsigned offsets) {
    unsigned lane=threadIdx.x&31, full=0xffffffffu;
    unsigned validB=__ballot_sync(full,vb), truth=0;
    // Same float subtraction and r2 expression as the native single-copy loop.
    for(int col=0;col<32;col++) {
        float bx=__shfl_sync(full,b.x,col),by=__shfl_sync(full,b.y,col),bz=__shfl_sync(full,b.z,col);
        float dx=bx-a.x,dy=by-a.y,dz=bz-a.z;
        float r2=dx*dx+dy*dy+dz*dz;
        if(va && (validB&(1u<<col)) && r2<FASTPO_STATS_CUTOFF_SQUARED) truth|=1u<<col;
    }
    int kept=fpCountSum(__popc(mask));
    int beforeValid=fpCountSum(va?__popc(validB):0);
    int afterValid=fpCountSum(va?__popc(mask&validB):0);
    int beforeExact=fpCountSum(__popc(truth));
    int afterExact=fpCountSum(__popc(truth&mask));
    int missed=fpCountSum(__popc(truth&~mask));
    if(lane==0) {
        atomicAdd(&fastpoCounters[1],1ull);
        atomicAdd(&fastpoCounters[2],1024ull);
        atomicAdd(&fastpoCounters[3],(unsigned long long)kept);
        atomicAdd(&fastpoCounters[4],(unsigned long long)beforeValid);
        atomicAdd(&fastpoCounters[5],(unsigned long long)afterValid);
        atomicAdd(&fastpoCounters[6],(unsigned long long)beforeExact);
        atomicAdd(&fastpoCounters[7],(unsigned long long)afterExact);
        atomicAdd(&fastpoCounters[8],32ull);
#ifdef FASTPO_SCREEN_COMPACT
        atomicAdd(&fastpoCounters[9],(unsigned long long)((kept+31)/32));
        atomicAdd(&fastpoCounters[11],kept==0?1ull:0ull);
#else
        atomicAdd(&fastpoCounters[9],(unsigned long long)__popc(offsets));
        atomicAdd(&fastpoCounters[11],offsets==0?1ull:0ull);
#endif
        atomicAdd(&fastpoCounters[13],(unsigned long long)missed);
    }
}
#endif
