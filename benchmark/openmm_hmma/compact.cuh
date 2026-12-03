// Warp-private queue: preserve tile data reuse while redistributing surviving pairs.
                unsigned fastpoValidB=__ballot_sync(0xffffffffu,atomIndices[threadIdx.x]<NUM_ATOMS);
                fastpoMask &= fastpoValidB;
                if(atom1>=NUM_ATOMS) fastpoMask=0;
#ifdef FASTPO_SCREEN_STATS
                fpCountTile(posq1,shflPosq,atom1<NUM_ATOMS,atomIndices[threadIdx.x]<NUM_ATOMS,fastpoMask,0);
                unsigned fastpoActualSteps=0;
#endif
                real4 fastpoOriginalA=posq1,fastpoOriginalB=shflPosq;
                FASTPO_SAVE_PAIR_PARAMETERS
                unsigned short* fastpoQueue=fastpoPackedQueue+(threadIdx.x/32)*1024;
#ifdef INCLUDE_FORCES
                real* fastpoAcc=fastpoPackedForces+(threadIdx.x/32)*192;
                for(int k=0;k<3;k++) {
                    fastpoAcc[3*tgx+k]=0;
                    fastpoAcc[96+3*tgx+k]=0;
                }
#endif
                unsigned fastpoDegree=__popc(fastpoMask),fastpoPrefix=fastpoDegree;
                for(int distance=1;distance<32;distance*=2) {
                    unsigned value=__shfl_up_sync(0xffffffffu,fastpoPrefix,distance);
                    if(tgx>=distance) fastpoPrefix+=value;
                }
                unsigned fastpoTotal=__shfl_sync(0xffffffffu,fastpoPrefix,31);
                unsigned fastpoWrite=fastpoPrefix-fastpoDegree;
                while(fastpoMask) {
                    unsigned col=__ffs(fastpoMask)-1;
                    fastpoQueue[fastpoWrite++]=(unsigned short)((tgx<<5)|col);
                    fastpoMask &= fastpoMask-1;
                }
                __syncwarp();
                for(unsigned fastpoBase=0;fastpoBase<fastpoTotal;fastpoBase+=32) {
#ifdef FASTPO_SCREEN_STATS
                    fastpoActualSteps++;
#endif
                    unsigned fastpoSlot=fastpoBase+tgx;
                    unsigned fastpoCode=fastpoSlot<fastpoTotal?fastpoQueue[fastpoSlot]:0;
                    unsigned fastpoA=fastpoCode>>5,fastpoB=fastpoCode&31;
                    real4 posq1=make_real4(real_shfl(fastpoOriginalA.x,fastpoA),real_shfl(fastpoOriginalA.y,fastpoA),
                        real_shfl(fastpoOriginalA.z,fastpoA),real_shfl(fastpoOriginalA.w,fastpoA));
                    real4 posq2=make_real4(real_shfl(fastpoOriginalB.x,fastpoB),real_shfl(fastpoOriginalB.y,fastpoB),
                        real_shfl(fastpoOriginalB.z,fastpoB),real_shfl(fastpoOriginalB.w,fastpoB));
                    unsigned atom1=x*TILE_SIZE+fastpoA;
                    unsigned atom2=__shfl_sync(0xffffffffu,atomIndices[threadIdx.x],fastpoB);
                    FASTPO_GATHER_PAIR_PARAMETERS
                    if(fastpoSlot<fastpoTotal) {
                        real3 delta=make_real3(posq2.x-posq1.x,posq2.y-posq1.y,posq2.z-posq1.z);
                        real r2=delta.x*delta.x+delta.y*delta.y+delta.z*delta.z;
                        real invR=RSQRT(r2);
                        real r=r2*invR;
#ifdef USE_SYMMETRIC
                        real dEdR=0.0f;
#else
                        real3 dEdR1=make_real3(0),dEdR2=make_real3(0);
#endif
#ifdef USE_EXCLUSIONS
                        bool isExcluded=(atom1>=NUM_ATOMS || atom2>=NUM_ATOMS);
#endif
                        real tempEnergy=0.0f;
                        const real interactionScale=1.0f;
                        COMPUTE_INTERACTION
                        energy+=tempEnergy;
#ifdef INCLUDE_FORCES
#ifdef USE_SYMMETRIC
                        delta*=dEdR;
                        atomicAdd(&fastpoAcc[3*fastpoA],-delta.x);
                        atomicAdd(&fastpoAcc[3*fastpoA+1],-delta.y);
                        atomicAdd(&fastpoAcc[3*fastpoA+2],-delta.z);
                        atomicAdd(&fastpoAcc[96+3*fastpoB],delta.x);
                        atomicAdd(&fastpoAcc[96+3*fastpoB+1],delta.y);
                        atomicAdd(&fastpoAcc[96+3*fastpoB+2],delta.z);
#else
                        atomicAdd(&fastpoAcc[3*fastpoA],-dEdR1.x);
                        atomicAdd(&fastpoAcc[3*fastpoA+1],-dEdR1.y);
                        atomicAdd(&fastpoAcc[3*fastpoA+2],-dEdR1.z);
                        atomicAdd(&fastpoAcc[96+3*fastpoB],dEdR2.x);
                        atomicAdd(&fastpoAcc[96+3*fastpoB+1],dEdR2.y);
                        atomicAdd(&fastpoAcc[96+3*fastpoB+2],dEdR2.z);
#endif
#endif
                    }
                }
                __syncwarp();
#ifdef INCLUDE_FORCES
                force=make_real3(fastpoAcc[3*tgx],fastpoAcc[3*tgx+1],fastpoAcc[3*tgx+2]);
                shflForce=make_real3(fastpoAcc[96+3*tgx],fastpoAcc[96+3*tgx+1],fastpoAcc[96+3*tgx+2]);
#endif
#ifdef FASTPO_SCREEN_STATS
                if(tgx==0) atomicAdd(&fastpoCounters[10],(unsigned long long)fastpoActualSteps);
#endif
