#pragma once
// The dimensionless Ewald force screening factor for alpha*r.
__device__ __forceinline__ float ewald_screen(float ar,float alpha,float r2) {
    float t=__fdividef(1.0f,fmaf(0.32759109139442444f,ar,1.0f));
    float p=fmaf(t,1.0614054203033447f,-1.453152060508728f);
    p=fmaf(p,t,1.421413779258728f);
    p=fmaf(p,t,-0.2844967246055603f);
    p=fmaf(p,t,0.2548295855522156f)*t;
    float exponent=((alpha*alpha)*r2)*-1.4426950216293335f,exponential;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(exponential):"f"(exponent));
    float screened=exponential*fmaf(ar,1.128379225730896f,p);
    return screened;
}
