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
#ifdef FASTPO_COMPACT_REDUCE
                const unsigned fastpoStride=96,fastpoBOffset=0;
#else
                const unsigned fastpoStride=192,fastpoBOffset=96;
#endif
                real* fastpoAcc=fastpoPackedForces+(threadIdx.x/32)*fastpoStride;
                for(int k=0;k<3;k++) {
#ifndef FASTPO_COMPACT_REDUCE
                    fastpoAcc[3*tgx+k]=0;
#endif
                    fastpoAcc[fastpoBOffset+3*tgx+k]=0;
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
#if defined(INCLUDE_FORCES) && defined(FASTPO_COMPACT_REDUCE)
                    real3 fastpoContributionA=make_real3(0),fastpoContributionB=make_real3(0);
#endif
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
#ifdef FASTPO_COMPACT_REDUCE
                        fastpoContributionA=make_real3(-delta.x,-delta.y,-delta.z);
                        fastpoContributionB=delta;
#else
                        atomicAdd(&fastpoAcc[3*fastpoA],-delta.x);
                        atomicAdd(&fastpoAcc[3*fastpoA+1],-delta.y);
                        atomicAdd(&fastpoAcc[3*fastpoA+2],-delta.z);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB],delta.x);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+1],delta.y);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+2],delta.z);
#endif
#else
#ifdef FASTPO_COMPACT_REDUCE
                        fastpoContributionA=make_real3(-dEdR1.x,-dEdR1.y,-dEdR1.z);
                        fastpoContributionB=dEdR2;
#else
                        atomicAdd(&fastpoAcc[3*fastpoA],-dEdR1.x);
                        atomicAdd(&fastpoAcc[3*fastpoA+1],-dEdR1.y);
                        atomicAdd(&fastpoAcc[3*fastpoA+2],-dEdR1.z);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB],dEdR2.x);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+1],dEdR2.y);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+2],dEdR2.z);
#endif
#endif
#endif
                    }
#if defined(INCLUDE_FORCES) && defined(FASTPO_COMPACT_REDUCE)
                    // Queue order groups A IDs. Reduce each contiguous segment before shared atomics.
                    for(int distance=1;distance<32;distance*=2) {
                        unsigned previousA=__shfl_up_sync(0xffffffffu,fastpoA,distance);
                        real px=real_shfl(fastpoContributionA.x,(tgx-distance)&31);
                        real py=real_shfl(fastpoContributionA.y,(tgx-distance)&31);
                        real pz=real_shfl(fastpoContributionA.z,(tgx-distance)&31);
                        if(tgx>=distance && previousA==fastpoA) {
                            fastpoContributionA.x+=px;fastpoContributionA.y+=py;fastpoContributionA.z+=pz;
                        }
                    }
                    // Original lane owns one A row. Gather its last segment sum and keep A in registers.
                    unsigned fastpoLast=(fastpoPrefix<fastpoBase+32?fastpoPrefix:fastpoBase+32)-1-fastpoBase;
                    real fastpoOwnerX=real_shfl(fastpoContributionA.x,fastpoLast&31);
                    real fastpoOwnerY=real_shfl(fastpoContributionA.y,fastpoLast&31);
                    real fastpoOwnerZ=real_shfl(fastpoContributionA.z,fastpoLast&31);
                    if(fastpoDegree>0 && fastpoPrefix>fastpoBase && fastpoPrefix-fastpoDegree<fastpoBase+32) {
                        force.x+=fastpoOwnerX;force.y+=fastpoOwnerY;force.z+=fastpoOwnerZ;
                    }
                    if(fastpoSlot<fastpoTotal) {
#ifndef FASTPO_COMPACT_GROUP_B
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB],fastpoContributionB.x);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+1],fastpoContributionB.y);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+2],fastpoContributionB.z);
#endif
                    }
#ifdef FASTPO_COMPACT_GROUP_B
                    // All members of each disjoint subgroup execute the same masked shuffles.
                    unsigned fastpoGroup=__match_any_sync(0xffffffffu,fastpoSlot<fastpoTotal?fastpoB:32+tgx);
                    unsigned fastpoRemaining=fastpoGroup;
                    real3 fastpoGroupSum=make_real3(0);
                    while(fastpoRemaining) {
                        unsigned source=__ffs(fastpoRemaining)-1;
                        fastpoGroupSum.x+=__shfl_sync(fastpoGroup,fastpoContributionB.x,source);
                        fastpoGroupSum.y+=__shfl_sync(fastpoGroup,fastpoContributionB.y,source);
                        fastpoGroupSum.z+=__shfl_sync(fastpoGroup,fastpoContributionB.z,source);
                        fastpoRemaining &= fastpoRemaining-1;
                    }
                    if(fastpoSlot<fastpoTotal && tgx==(unsigned)(__ffs(fastpoGroup)-1)) {
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB],fastpoGroupSum.x);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+1],fastpoGroupSum.y);
                        atomicAdd(&fastpoAcc[fastpoBOffset+3*fastpoB+2],fastpoGroupSum.z);
                    }
#endif
#endif
                }
                __syncwarp();
#ifdef INCLUDE_FORCES
#ifndef FASTPO_COMPACT_REDUCE
                force=make_real3(fastpoAcc[3*tgx],fastpoAcc[3*tgx+1],fastpoAcc[3*tgx+2]);
#endif
                shflForce=make_real3(fastpoAcc[fastpoBOffset+3*tgx],fastpoAcc[fastpoBOffset+3*tgx+1],fastpoAcc[fastpoBOffset+3*tgx+2]);
#endif
#ifdef FASTPO_SCREEN_STATS
                if(tgx==0) atomicAdd(&fastpoCounters[10],(unsigned long long)fastpoActualSteps);
#endif
