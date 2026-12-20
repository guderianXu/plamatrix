#pragma once
namespace plamatrix::internal::candidates
{
inline constexpr const char* candidateOpenClSource = R"CLC(
typedef struct {
    uint operation,n,na,nb,predicate,kind,rank;
    uint input[3],output[3],window[3],stride[3],padding[3],dilation[3];
    uint flags,threshold_lo,threshold_hi,fill_lo,fill_hi;
} Params;
int evaluate(scalar_t a, scalar_t b, uint op)
{
    if(op==0) return a==b; if(op==1) return a!=b;
    if(op==2) return a>b; if(op==3) return a>=b;
    if(op==4) return a<b; if(op==5) return a<=b;
    if(op==6) return a!=0 && b!=0; if(op==7) return a!=0 || b!=0;
    return a==0;
}
scalar_t neighbor(__global const scalar_t* a, uint index, Params p)
{
#if IS_FLOAT
    uint pos[3]; uint remaining=index;
    for(int d=2;d>=0;--d) { pos[d]=remaining%p.output[d]; remaining/=p.output[d]; }
    uint volume=p.input[0]*p.input[1]*p.input[2];
    scalar_t center=0, best=-INFINITY;
    int extrema=p.flags&1, strict=p.flags&2, border=p.flags&4;
    int maximum=(p.flags&8)!=0, minimum=(p.flags&16)!=0;
    if(extrema)
    {
        for(int d=0;d<3;++d)
            if(border && (pos[d]<p.window[d]/2 || (long)pos[d]>=(long)p.input[d]-p.window[d]/2)) return 0;
        center=a[remaining*volume+(pos[0]*p.input[1]+pos[1])*p.input[2]+pos[2]];
#if IS_DOUBLE
        scalar_t threshold=as_double(((ulong)p.threshold_hi<<32)|p.threshold_lo);
#else
        scalar_t threshold=as_float(p.threshold_lo);
#endif
        if(!isfinite(center) || fabs(center)<threshold) return 0;
    }
    for(uint z=0;z<p.window[0];++z)
    for(uint y=0;y<p.window[1];++y)
    for(uint x=0;x<p.window[2];++x)
    {
        long iz=(long)pos[0]*p.stride[0]-p.padding[0]+z*p.dilation[0];
        long iy=(long)pos[1]*p.stride[1]-p.padding[1]+y*p.dilation[1];
        long ix=(long)pos[2]*p.stride[2]-p.padding[2]+x*p.dilation[2];
        if(iz<0 || iy<0 || ix<0 || iz>=p.input[0] || iy>=p.input[1] || ix>=p.input[2]) continue;
        if(extrema && iz==pos[0] && iy==pos[1] && ix==pos[2]) continue;
        scalar_t value=a[remaining*volume+(iz*p.input[1]+iy)*p.input[2]+ix];
        if(extrema)
        {
            if(!isfinite(value)) return 0;
            maximum=maximum && (strict ? center>value : center>=value);
            minimum=minimum && (strict ? center<value : center<=value);
        }
        else if(isnan(value) || value>best) best=value;
    }
    return extrema ? (scalar_t)(maximum || minimum) : best;
#else
    return 0;
#endif
}
__kernel void candidates(__global const scalar_t* a, __global const scalar_t* b, __global uchar* out,
                         __global uint* prefix, __global uint* blocks, __global long* count, Params p)
{
    uint tid=get_local_id(0);
    __local uint scan[64];
    if(p.operation==2)
    {
        for(uint group=get_group_id(0);group<(p.n+63)/64;group+=get_num_groups(0))
        {
            uint i=group*64+tid; uint keep=i<p.n && ((__global const uchar*)a)[i]!=0;
            scan[tid]=keep; barrier(CLK_LOCAL_MEM_FENCE);
            for(uint step=1;step<64;step*=2)
            {
                uint v=scan[tid]+(tid>=step ? scan[tid-step] : 0);
                barrier(CLK_LOCAL_MEM_FENCE); scan[tid]=v; barrier(CLK_LOCAL_MEM_FENCE);
            }
            if(i<p.n) { prefix[i]=scan[tid]-keep; ((__global long*)out)[i]=-1; }
            if(tid==63) blocks[group]=scan[63];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        return;
    }
    if(p.operation==5)
    {
        if(get_global_id(0)==0)
        {
            uint total=0;
            for(uint i=0;i<(p.n+63)/64;++i) { uint v=blocks[i]; blocks[i]=total; total+=v; }
            count[0]=(long)total;
        }
        return;
    }
    for(uint i=get_global_id(0);i<p.n;i+=get_global_size(0))
    {
        if(p.operation==6)
        {
            if(((__global const uchar*)a)[i]) ((__global long*)out)[prefix[i]+blocks[i/64]]=(long)i;
        }
        else if(p.operation==0) out[i]=(uchar)evaluate(a[p.na==1?0:i],b[p.nb==1?0:i],p.predicate);
        else if(p.operation==1)
        {
            scalar_t v=neighbor(a,i,p);
            if(p.flags&1) out[i]=(uchar)(v!=0); else ((__global scalar_t*)out)[i]=v;
        }
        else if(p.operation==3)
        {
            long idx=((__global const long*)b)[i];
            ((__global scalar_t*)out)[i]=idx>=0 ? a[idx] : (scalar_t)0;
        }
        else if(p.operation==4)
        {
            uint row=i/p.rank, axis=i%p.rank;
            long value=row<p.na ? ((__global const long*)a)[row] : -1;
            long fill=as_long(((ulong)p.fill_hi<<32)|p.fill_lo);
            for(uint d=p.rank;d>axis+1;--d) if(value>=0) value/=((__global const long*)b)[d-1];
            ((__global long*)out)[i]=value<0 ? fill : value%((__global const long*)b)[axis];
        }
    }
}
)CLC";
}
