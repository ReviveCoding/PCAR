// CUDA source for the fixed-width causal PCAR operator.
// Pointers into contiguous [batch, T, 3, width]. One thread per output scalar.
typedef unsigned short bf;
__device__ __forceinline__ float read(const bf* x) {return __uint_as_float((unsigned)(*x)<<16);}
__device__ __forceinline__ bf cast(float x) {
    unsigned int u=__float_as_uint(x);
    return (bf)((u+0x7fffU+((u>>16)&1U))>>16);
}
__device__ __forceinline__ float r(float x) {return __uint_as_float((unsigned)cast(x)<<16);}
__device__ __forceinline__ float conv(const bf* x,const float* w,int D,int p) {
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<4;++j) if(j<=p) {
        const bf* z=x-3*D*j;
        acc=r(acc+r(r(read(z+D)*read(z+2*D))*r(w[j*D])));
    }
    return acc;
}
extern "C" __global__ void forward15(const bf* X,const float* W,const float* G,bf* O,int D,int T,int N,int kind){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    int d=i%D,p=(i/D)%T;
    const bf* x=X+(i/D)*3*D+d;
    float z=r(read(x)*conv(x,W+d,D,p));
    if(kind==6 && p>=3){
        // Match c4_residual(center) under CUDA autocast. Round all BF16
        // intermediates explicitly before the autocast FP32 squares.
        float u=r(read(x+D)-r(r(r(read(x-2*D)+read(x-5*D))+read(x-8*D))/3.f));
        float v=r(read(x-D)-r(r(r(read(x+2*D)+read(x-4*D))+read(x-7*D))/3.f));
        float a=r(u+v), b=r(u-v);
        float gate=r(r(.375f*r(G[d]))*r(1.f+r(.5f*r(tanhf(read(x))))));
        z+=gate*(.25f*(a*a-b*b));
    } else if(kind && p>=3){
        float u=r(read(x+D)-read(x-5*D));
        float v=r(read(x-D)-read(x-7*D));
        float g=r(G[d]);
        if(kind==3)z+=r(r(u*v)*r(.25f*g));
        else{
            float a=r(u+v),b=r(u-v);
            if(kind>=4){
                // torch.autocast promotes square and the following addition to FP32.
                float s=a*a+(kind==5?1.f:-1.f)*b*b;
                z+=s*r(.0625f*g);
            } else {
                float s=r(r(a*a)+((kind==2||kind==5)?1.f:-1.f)*r(b*b));
                z+=r(s*r(.0625f*g));
            }
        }
    }
    O[i]=cast(z);
}
// Gradients use the real polynomial with BF16-rounded forward intermediates.
// Accumulate delayed taps and partial gradients in float32. Validate vs torch.
extern "C" __global__ void backward15(const bf* X,const float* W,const float* G,const bf* Z,bf* DX,float* TEMP,int D,int T,int N,int kind){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    int d=i%D,p=(i/D)%T;
    const bf* x=X+(i/D)*3*D+d;
    bf* dx=DX+(i/D)*3*D+d;
    bool compact=kind>=8;
    kind=kind%8;
    float z=read(Z+i),a=0.f,dk=0.f,dv=0.f;
    dx[0]=cast(z*conv(x,W+d,D,p));
    #pragma unroll
    for(int j=0;j<4;++j) {
        float dw=0.f;
        if(!compact && j<=p){
            const bf* h=x-3*D*j;
            dw=r(z*read(x))*r(read(h+D)*read(h+2*D));
        }
        if(!compact)TEMP[i+j*N]=dw;
        if(p+j<T){
            const bf* h=x+3*D*j;
            float dz=read(Z+i+j*D);
            a+=r(r(dz*read(h))*r(W[d+j*D]));
            if(kind && p+j>=3){
                float u=r(read(h+D)-read(h-5*D));
                float v=r(read(h-D)-read(h-7*D));
                float g=r(G[d])*.25f*dz;
                if(j==0 || j==2)dk+=(j==0?g:-g)*((kind==2||kind==5)?u:v);
                else dv+=(j==1?g:-g)*((kind==2||kind==5)?v:u);
            }
        }
    }
    dx[D]=cast(dk+a*read(x+2*D));dx[2*D]=cast(dv+a*read(x+D));
    if(kind){
        float dg=0.f;
        if(p>=3){
            float u=r(read(x+D)-read(x-5*D)),v=r(read(x-D)-read(x-7*D));
            dg=z*((kind==2||kind==5)?.125f*(u*u+v*v):.25f*u*v);
        }
        TEMP[compact?i:i+4*N]=dg;
    }
}

// One B*T*D plane at a time. Preserve the old reduction order in PyTorch.
// The gain plane is already produced by backward15 for nonzero kinds.
extern "C" __global__ void tap15(const bf* X,const bf* Z,float* TEMP,int D,int T,int N,int j){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    int p=(i/D)%T;
    float dw=0.f;
    if(j<=p){
        const bf* x=X+(i/D)*3*D+i%D;
        const bf* h=x-3*D*j;
        dw=r(read(Z+i)*read(x))*r(read(h+D)*read(h+2*D));
    }
    TEMP[i]=dw;
}
