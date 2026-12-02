#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
struct Header{uint32_t magic,n,ne;float cutoff,alpha,lx,ly,lz;};
struct Particle{float x,y,z,q,s,e;};
struct Exception{int i,j;float q,s,e;};
struct Edge{int j;float q,s,e;};
struct Box{int x,y,z;float lx,ly,lz,cut,alpha;};
static_assert(sizeof(Header)==32 && sizeof(Particle)==24 && sizeof(Exception)==20 && sizeof(Edge)==16,"binary layout");
constexpr float K=138.93545764438198f;
__device__ float mi(float x,float l){return x-l*nearbyintf(x/l);}
__device__ int wrap(int x,int n){return x<0?x+n:(x>=n?x-n:x);}
__global__ void keys(const Particle*p,unsigned*k,unsigned*id,int n,Box b){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){Particle a=p[i];float x=a.x-b.lx*floorf(a.x/b.lx),y=a.y-b.ly*floorf(a.y/b.ly),z=a.z-b.lz*floorf(a.z/b.lz);int cx=min(int(x*b.x/b.lx),b.x-1),cy=min(int(y*b.y/b.ly),b.y-1),cz=min(int(z*b.z/b.lz),b.z-1);k[i]=(cz*b.y+cy)*b.x+cx;id[i]=i;}}
__global__ void ranges(const Particle*p,const unsigned*k,const unsigned*id,Particle*s,int*lo,int*hi,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){s[i]=p[id[i]];unsigned c=k[i];if(i==0||k[i-1]!=c)lo[c]=i;if(i==n-1||k[i+1]!=c)hi[c]=i+1;}}
__device__ bool excluded(int j,int begin,int end,const Edge*ed){int limit=end;while(begin<end){int m=(begin+end)/2;if(ed[m].j<j)begin=m+1;else end=m;}return begin<limit&&ed[begin].j==j;}
__device__ void addpair(Particle a,Particle c,Box b,float3 &f,unsigned oid,int beg,int end,const Edge*ed){float x=mi(a.x-c.x,b.lx),y=mi(a.y-c.y,b.ly),z=mi(a.z-c.z,b.lz),r2=x*x+y*y+z*z;if(r2>0&&r2<b.cut*b.cut&&(beg==end||!excluded(oid,beg,end,ed))){float ir=rsqrtf(r2),ar=b.alpha/ir,s=.5f*(a.s+c.s),s2=s*s/r2,s6=s2*s2*s2;float v=K*a.q*c.q*(erfcf(ar)*ir+1.1283791670955126f*b.alpha*expf(-ar*ar))/r2+24*sqrtf(a.e*c.e)*s6*(2*s6-1)/r2;f.x+=v*x;f.y+=v*y;f.z+=v*z;}}
template<int BS,bool SHARED> __global__ void pairkernel(const Particle*p,const unsigned*k,const unsigned*id,const int*lo,const int*hi,const int*off,const Edge*ed,float3*out,int n,Box b){
 __shared__ Particle tile[BS]; __shared__ unsigned ids[BS];
 // Shared variant assigns one CTA per occupied-cell chunk; all lanes traverse identical neighbor tiles.
 int cell=SHARED?int(blockIdx.x):0;
 int first=SHARED?lo[cell]:0,last=SHARED?hi[cell]:0;
 if(SHARED && first<0)return;
 int chunks=SHARED?(last-first+BS-1)/BS:1;
 for(int chunk=0;chunk<chunks;chunk++){
 int i=SHARED?first+chunk*BS+threadIdx.x:int(blockIdx.x)*BS+threadIdx.x;
 bool active=i<n&&(!SHARED||i<last);Particle a{};unsigned oid=0;int beg=0,end=0;float3 f{0,0,0};int c=cell;
 if(active){a=p[i];oid=id[i];beg=off[oid];end=off[oid+1];if(!SHARED)c=k[i];}
 int cx=c%b.x,cy=(c/b.x)%b.y,cz=c/(b.x*b.y);
 for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
 int nb=(wrap(cz+dz,b.z)*b.y+wrap(cy+dy,b.y))*b.x+wrap(cx+dx,b.x),l=lo[nb],h=hi[nb];
 if(SHARED){if(l>=0)for(int t=l;t<h;t+=BS){int j=t+threadIdx.x;if(j<h){tile[threadIdx.x]=p[j];ids[threadIdx.x]=id[j];}__syncthreads();if(active)for(int u=0;u<min(BS,h-t);u++)if(ids[u]!=oid)addpair(a,tile[u],b,f,ids[u],beg,end,ed);__syncthreads();}}
 else if(active&&l>=0)for(int j=l;j<h;j++)if(id[j]!=oid)addpair(a,p[j],b,f,id[j],beg,end,ed);
 }if(active)out[i]=f;
 }
}
__global__ void correction(const Particle*original,const unsigned*id,const int*off,const Edge*ed,const float3*pair,float3*out,int n,Box b){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;int oi=id[i];Particle a=original[oi];float3 f=pair[i];for(int t=off[oi];t<off[oi+1];t++){Edge ex=ed[t];Particle c=original[ex.j];float x=mi(a.x-c.x,b.lx),y=mi(a.y-c.y,b.ly),z=mi(a.z-c.z,b.lz),r2=x*x+y*y+z*z,ir=rsqrtf(r2),ar=b.alpha/ir;float v=-K*a.q*c.q*(erff(ar)*ir-1.1283791670955126f*b.alpha*expf(-ar*ar))/r2;f.x+=v*x;f.y+=v*y;f.z+=v*z;x=a.x-c.x;y=a.y-c.y;z=a.z-c.z;r2=x*x+y*y+z*z;ir=rsqrtf(r2);float s2=ex.s*ex.s/r2,s6=s2*s2*s2;v=K*ex.q*ir/r2+24*ex.e*s6*(2*s6-1)/r2;f.x+=v*x;f.y+=v*y;f.z+=v*z;}out[oi]=f;}
template<class T>T* alloc(size_t n){T*p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T>T* upload(const std::vector<T>&v){T*p=alloc<T>(std::max(size_t(1),v.size()));if(v.size())CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
template<int BS,bool SH>void launch(const Particle*p,const unsigned*k,const unsigned*id,const int*lo,const int*hi,const int*off,const Edge*ed,float3*out,int n,int nc,Box b){pairkernel<BS,SH><<<SH?nc:(n+BS-1)/BS,BS>>>(p,k,id,lo,hi,off,ed,out,n,b);}
int main(int argc,char**argv){if(argc<2){fprintf(stderr,"usage: dhfr_pair input.bin [device=0]\n");return 1;}CK(cudaSetDevice(argc>2?atoi(argv[2]):0));cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,argc>2?atoi(argv[2]):0));FILE*file=fopen(argv[1],"rb");if(!file){perror(argv[1]);return 1;}Header h;auto read=[&](void*p,size_t s,size_t n){if(fread(p,s,n,file)!=n){fprintf(stderr,"truncated input\n");exit(1);}};read(&h,sizeof(h),1);if(h.magic!=0x44484652||h.n>2147483647u){fprintf(stderr,"bad header\n");return 1;}std::vector<Particle> p(h.n);std::vector<Exception> ex(h.ne);std::vector<double> ref(size_t(h.n)*3);read(p.data(),sizeof(Particle),h.n);read(ex.data(),sizeof(Exception),h.ne);read(ref.data(),8,ref.size());if(fgetc(file)!=EOF){fprintf(stderr,"trailing data\n");return 1;}fclose(file);
 Box b{int(floor(h.lx/h.cutoff)),int(floor(h.ly/h.cutoff)),int(floor(h.lz/h.cutoff)),h.lx,h.ly,h.lz,h.cutoff,h.alpha};if(std::min({b.x,b.y,b.z})<3){fprintf(stderr,"need >=3 cells each axis\n");return 1;}int n=h.n,nc=b.x*b.y*b.z;std::vector<std::vector<Edge>>adj(n);for(auto e:ex){if(e.i<0||e.j<0||e.i>=n||e.j>=n||e.i==e.j)return 1;adj[e.i].push_back({e.j,e.q,e.s,e.e});adj[e.j].push_back({e.i,e.q,e.s,e.e});}std::vector<int>off(n+1);std::vector<Edge>ed;for(int i=0;i<n;i++){std::sort(adj[i].begin(),adj[i].end(),[](Edge a,Edge b){return a.j<b.j;});off[i]=ed.size();ed.insert(ed.end(),adj[i].begin(),adj[i].end());}off[n]=ed.size();ed.push_back({-1,0,0,0});
 auto dp=upload(p);auto ds=alloc<Particle>(n);auto dk=alloc<unsigned>(n),dks=alloc<unsigned>(n),di=alloc<unsigned>(n),dis=alloc<unsigned>(n);auto dlo=alloc<int>(nc),dhi=alloc<int>(nc),dof=upload(off);auto de=upload(ed);auto df=alloc<float3>(n),dout=alloc<float3>(n);size_t bytes=0;cub::DeviceRadixSort::SortPairs(nullptr,bytes,dk,dks,di,dis,n);void*tmp;CK(cudaMalloc(&tmp,bytes));cudaEvent_t a,z,mid;CK(cudaEventCreate(&a));CK(cudaEventCreate(&z));CK(cudaEventCreate(&mid));CK(cudaEventRecord(a));keys<<<(n+255)/256,256>>>(dp,dk,di,n,b);CK(cub::DeviceRadixSort::SortPairs(tmp,bytes,dk,dks,di,dis,n));CK(cudaMemset(dlo,255,nc*4));CK(cudaMemset(dhi,0,nc*4));ranges<<<(n+255)/256,256>>>(dp,dks,dis,ds,dlo,dhi,n);CK(cudaEventRecord(z));CK(cudaEventSynchronize(z));float build;CK(cudaEventElapsedTime(&build,a,z));std::vector<unsigned> coverage(n);CK(cudaMemcpy(coverage.data(),dis,n*sizeof(unsigned),cudaMemcpyDeviceToHost));std::sort(coverage.begin(),coverage.end());for(int i=0;i<n;i++)if(coverage[i]!=unsigned(i)){fprintf(stderr,"sorted ID coverage failure at %d\n",i);return 3;}printf("{\"device\":\"%s\",\"n\":%d,\"exceptions\":%u,\"cells\":[%d,%d,%d],\"build_ms\":%.9g,\"id_coverage_bijection\":true,\"variants\":[",prop.name,n,h.ne,b.x,b.y,b.z,build);
 for(int variant=0;variant<6;variant++){int bs=64<<(variant%3);bool sh=variant>=3;auto run=[&](){if(sh){if(bs==64)launch<64,true>(ds,dks,dis,dlo,dhi,dof,de,df,n,nc,b);if(bs==128)launch<128,true>(ds,dks,dis,dlo,dhi,dof,de,df,n,nc,b);if(bs==256)launch<256,true>(ds,dks,dis,dlo,dhi,dof,de,df,n,nc,b);}else{if(bs==64)launch<64,false>(ds,dks,dis,dlo,dhi,dof,de,df,n,nc,b);if(bs==128)launch<128,false>(ds,dks,dis,dlo,dhi,dof,de,df,n,nc,b);if(bs==256)launch<256,false>(ds,dks,dis,dlo,dhi,dof,de,df,n,nc,b);}};for(int t=0;t<5;t++){run();correction<<<(n+255)/256,256>>>(dp,dis,dof,de,df,dout,n,b);}CK(cudaDeviceSynchronize());std::vector<float>pt,ct,tt;for(int t=0;t<21;t++){CK(cudaEventRecord(a));run();CK(cudaEventRecord(mid));correction<<<(n+255)/256,256>>>(dp,dis,dof,de,df,dout,n,b);CK(cudaEventRecord(z));CK(cudaEventSynchronize(z));float x,y,total;CK(cudaEventElapsedTime(&x,a,mid));CK(cudaEventElapsedTime(&y,mid,z));CK(cudaEventElapsedTime(&total,a,z));pt.push_back(x);ct.push_back(y);tt.push_back(total);}std::vector<float3>out(n);CK(cudaMemcpy(out.data(),dout,n*sizeof(float3),cudaMemcpyDeviceToHost));long double err=0,norm=0;double maxabs=0,maxscaled=0;int nonfinite=0;for(int i=0;i<n;i++)for(int d=0;d<3;d++){double v=(&out[i].x)[d],r=ref[3*i+d],delta=v-r;if(!std::isfinite(v)){nonfinite++;continue;}err+=delta*delta;norm+=r*r;maxabs=std::max(maxabs,fabs(delta));maxscaled=std::max(maxscaled,fabs(delta)/std::max(1.,fabs(r)));}if(variant)printf(",");printf("{\"mode\":\"%s\",\"block\":%d,\"nrmse\":%.12g,\"max_abs\":%.12g,\"max_scaled\":%.12g,\"nonfinite\":%d,\"compared_components\":%lld",sh?"shared":"global",bs,sqrt(double(err/norm)),maxabs,maxscaled,nonfinite,3LL*n);auto array=[&](const char*name,const std::vector<float>&v){printf(",\"%s\":[",name);for(size_t i=0;i<v.size();i++)printf("%s%.9g",i?",":"",v[i]);printf("]");};array("pair_ms",pt);array("exception_scatter_ms",ct);array("total_ms",tt);printf("}");fflush(stdout);}printf("]}\n");}
