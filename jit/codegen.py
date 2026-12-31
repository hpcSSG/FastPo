"""Generate a directed, register-accumulating water-water CUDA kernel."""
import math
from .model import K


def literal(x):
    return float(x).hex() + "f"


def generate(model, lanes, shared_image=False):
    if lanes not in (4, 8, 16, 32):
        raise ValueError("invalid subgroup width")
    terms = []
    for i, qi in enumerate(model.charges):
        for j, qj in enumerate(model.charges):
            expressions = []
            if qi*qj:
                expressions.append(f"{literal(K*qi*qj)} * electro(r2, inv)")
            if i == j == 0:
                expressions.append("oxygen(r2, inv)")
            if not expressions:
                continue
            displacement = f"float3 d = delta(a[{i}], b[{j}], box);"
            if shared_image:
                displacement = "float3 d = center;" + "".join(
                    f" d.{axis} += da[{i}].{axis} - db[{j}].{axis};"
                    for axis in "xyz" if i or j)
            terms.append(f"""
        {{
            {displacement}
            float r2 = d.x*d.x + d.y*d.y + d.z*d.z;
            if (r2 < {literal(model.cutoff**2)}) {{
                float inv = rsqrtf(r2);
                float scale = {' + '.join(expressions)};
                f[{i}].x += d.x*scale;
                f[{i}].y += d.y*scale;
                f[{i}].z += d.z*scale;
            }}
        }}""")
    physics = radial_functions(model)
    reuse = """
        float3 center = delta(a[0],b[0],box);
        const float3 *da=relative+row*S, *db=relative+neighbors[k]*S;
    """ if shared_image else ""
    return f"""
constexpr int S={model.sites}, W={lanes};
__device__ __forceinline__ float3 delta(float3 a, float3 b, const float *L) {{
    float x=a.x-b.x, y=a.y-b.y, z=a.z-b.z;
    return make_float3(x-L[0]*nearbyintf(x/L[0]), y-L[1]*nearbyintf(y/L[1]),
                       z-L[2]*nearbyintf(z/L[2]));
}}
{physics}
extern "C" __global__ void piece_force(int n, const float3* __restrict__ xyz,
        const int* offsets, const int* neighbors, const float* box,
        const float3* __restrict__ relative, float3* out) {{
    int tid=blockIdx.x*blockDim.x+threadIdx.x, row=tid/W, lane=tid%W;
    unsigned mask=__ballot_sync(0xffffffffu, row<n);
    if (row>=n) return;
    const float3* a=xyz+row*S;
    float3 f[S]={{}};
    for(int k=offsets[row]+lane; k<offsets[row+1]; k+=W) {{
        const float3* b=xyz+neighbors[k]*S;
        {reuse}
        {''.join(terms)}
    }}
    #pragma unroll
    for(int i=0;i<S;i++) {{
        #pragma unroll
        for(int step=W/2;step;step/=2) {{
            f[i].x+=__shfl_down_sync(mask,f[i].x,step,W);
            f[i].y+=__shfl_down_sync(mask,f[i].y,step,W);
            f[i].z+=__shfl_down_sync(mask,f[i].z,step,W);
        }}
        if(!lane) out[row*S+i]=f[i];
    }}
}}
"""



def radial_functions(model):
    """Device functions shared by directed CSR and half-shell water kernels."""
    if model.alpha:
        electro = f"""
    float t = {literal(model.alpha)} * sqrtf(r2);
    return inv*inv*(inv*erfcf(t) + {literal(2*model.alpha/math.sqrt(math.pi))}*expf(-t*t));"""
        switch = ""
    else:
        # Same 1.2 nm Prolate polynomial and 1.0-1.2 nm force switch as tip4p/queue.
        electro = """
    float t = r2 - .72f, p = .000243450981f;
    p=fmaf(p,t,.00462990972f); p=fmaf(p,t,-.0278806514f);
    p=fmaf(p,t,.114936811f); p=fmaf(p,t,-.375424586f);
    p=fmaf(p,t,.936807172f); p=fmaf(p,t,-1.74846659f);
    p=fmaf(p,t,2.39546231f); p=fmaf(p,t,-2.33735950f);
    return inv*inv*inv - fmaf(p,t,1.47972958f);"""
        switch = """
    float u = fmaxf(0.f, sqrtf(r2)-1.f);
    f += u*u*inv*(3.f*.20675558521772397f-4.f*.58922322243492764f*u);"""
    c6 = 4*model.epsilon*model.sigma**6
    c12 = c6*model.sigma**6
    return f"""
__device__ __forceinline__ float electro(float r2, float inv) {{
    {electro}
}}
__device__ __forceinline__ float oxygen(float r2, float inv) {{
    float i2=inv*inv, i6=i2*i2*i2;
    float f=i2*i6*({literal(12*c12)}*i6 - {literal(6*c6)});
    {switch}
    return f;
}}
"""
