"""Tile-local compact pair task scheduling, preserving native force expressions."""
from pathlib import Path
import math


def validate_metrics(metrics):
    if (not all(math.isfinite(metrics[k]) for k in ('nrmse','max_scaled','max_abs')) or
            metrics['nrmse']>1.e-6 or metrics['max_scaled']>2.e-3):
        raise ValueError('Packed force accuracy failed')


def compact_tasks(masks, valid_a=0xffffffff, valid_b=0xffffffff):
    if len(masks)!=32 or any(not 0<=m<=0xffffffff for m in masks):
        raise ValueError('Expected 32 unsigned row masks')
    return [a*32+b for a,m in enumerate(masks) if valid_a&(1<<a)
            for b in range(32) if m&valid_b&(1<<b)]


def transform(cpp,cu,once):
    anchor='        if(value!="scalar" && value!="hmma")'
    cpp=once(cpp,anchor,'        if(value!="scalar" && value!="hmma" && value!="compact" && value!="compact-reduce" && value!="compact-group")')
    cpp=once(cpp,'FASTPO_FORCE_PREFILTER must be off, scalar, or hmma','FASTPO_FORCE_PREFILTER must be off, scalar, hmma, compact, compact-reduce, or compact-group')
    anchor='        defines["FASTPO_SCREEN_MODE"]=(value=="hmma"?"2":"1");'
    cpp=once(cpp,anchor,'''        defines["FASTPO_SCREEN_MODE"]=(value=="scalar"?"1":"2");
        if(value=="compact" || value=="compact-reduce" || value=="compact-group") defines["FASTPO_SCREEN_COMPACT"]="1";
        if(value=="compact-reduce" || value=="compact-group") defines["FASTPO_COMPACT_REDUCE"]="1";
        if(value=="compact-group") defines["FASTPO_COMPACT_GROUP_B"]="1";''')
    anchor='    replacements["LOAD_ATOM1_PARAMETERS"] = load1.str();'
    cpp=once(cpp,anchor,anchor+'''
    stringstream fastpoSave,fastpoGather;
    for(const ComputeParameterInfo& param : params) {
        string name=param.getName(),type=param.getType();
        fastpoSave << type << " fastpoOriginalA_" << name << "=" << name << "1;\\n";
        fastpoSave << type << " fastpoOriginalB_" << name << "=shfl" << name << ";\\n";
        fastpoGather << type << " " << name << "1," << name << "2;\\n";
        for(int component=0;component<param.getNumComponents();component++) {
            string suffix=(param.getNumComponents()==1?"":string(".")+suffixes[component]);
            fastpoGather << name << "1" << suffix << "=real_shfl(fastpoOriginalA_" << name << suffix << ",fastpoA);\\n";
            fastpoGather << name << "2" << suffix << "=real_shfl(fastpoOriginalB_" << name << suffix << ",fastpoB);\\n";
        }
    }
    replacements["FASTPO_SAVE_PAIR_PARAMETERS"]=fastpoSave.str();
    replacements["FASTPO_GATHER_PAIR_PARAMETERS"]=fastpoGather.str();
''')
    anchor='    __shared__ int atomIndices[THREAD_BLOCK_SIZE];'
    cu=once(cu,anchor,anchor+'''
#ifdef FASTPO_SCREEN_COMPACT
    __shared__ unsigned short fastpoPackedQueue[WARPS_PER_GROUP*1024];
#ifdef INCLUDE_FORCES
#ifdef FASTPO_COMPACT_REDUCE
    __shared__ real fastpoPackedForces[WARPS_PER_GROUP*96];
#else
    __shared__ real fastpoPackedForces[WARPS_PER_GROUP*192];
#endif
#endif
#endif''')
    begin=cu.index('                // Rotate row masks into loop-offset coordinates;')
    end=cu.index('            else\n#endif',begin)
    section=cu[begin:end]
    start=section.index('                unsigned fastpoOffsets=')
    original=section[start:]
    tail='            }\n'
    if not original.endswith(tail): raise ValueError('Unexpected single-copy branch ending')
    original=original[:-len(tail)]
    shader=(Path(__file__).parent/'compact.cuh').read_text()
    cu=cu[:begin]+'''#endif
#ifdef FASTPO_SCREEN_COMPACT
'''+shader+'''#else
#ifdef FASTPO_SCREEN_MODE
'''+original+'''#endif
            }
'''+cu[end:]
    return cpp,cu
