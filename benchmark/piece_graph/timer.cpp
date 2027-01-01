#include <openmm/HarmonicBondForce.h>
#include <openmm/internal/ContextImpl.h>
#include <chrono>
#include <vector>
#include <cstdio>
struct Probe: OpenMM::HarmonicBondForce {using Force::getContextImpl;};
extern "C" double measure(OpenMM::Context* ctx,int mode,int n,double* energy,double* force){
 try{
    Probe probe;
    auto& c=probe.getContextImpl(*ctx);
    std::vector<OpenMM::Vec3> f;
    c.getForces(f);
    auto t=std::chrono::steady_clock::now();
    for(int i=0;i<n;i++){
        if(mode==2){
            *energy=c.calcForcesAndEnergy(false,true,1);
            c.calcForcesAndEnergy(true,false,1);
        }else *energy=c.calcForcesAndEnergy(true,mode==1,1);
    }
    c.getForces(f);
    auto end=std::chrono::steady_clock::now();
    for(int i=0;i<f.size();i++)for(int k=0;k<3;k++)force[3*i+k]=f[i][k];
    return std::chrono::duration<double,std::micro>(end-t).count()/n;
 }catch(std::exception& e){fprintf(stderr,"%s\n",e.what());return -1;}
}
