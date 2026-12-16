"""GPU (CuPy) computation of the node features, with the same formulas as graph_core."""
import numpy as np
import cupy as cp
from .graph_core import sample, node_feature_inputs, node_feature_math
from .graph_core import NODE_FEATURE_NAMES, NODE_FEATURE_COUNT


def require_cuda():
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("CUDA GPU required; no CPU fallback")
    cp.zeros(1, dtype=cp.uint8)
    cp.cuda.get_current_stream().synchronize()
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']
    return name.decode() if isinstance(name, bytes) else str(name)


_STATS = cp.RawKernel(r'''
extern "C" __global__ void stats(const double* p, const long long* b,
                                 double* out, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    long long lo=b[i], hi=b[i+1];
    double sum0=0,sum1=0,length=0;
    double min0=p[2*lo],min1=p[2*lo+1],max0=min0,max1=min1;
    for(long long j=lo;j<hi;j++) {
        double x=p[2*j],y=p[2*j+1];
        sum0+=x; sum1+=y;
        min0=fmin(min0,x);min1=fmin(min1,y);
        max0=fmax(max0,x);max1=fmax(max1,y);
        if(j>lo) { double dx=x-p[2*(j-1)],dy=y-p[2*(j-1)+1];
                   length+=sqrt(dx*dx+dy*dy); }
    }
    out[7*i]=length;out[7*i+1]=sum0/(hi-lo);out[7*i+2]=sum1/(hi-lo);
    out[7*i+3]=min0;out[7*i+4]=min1;out[7*i+5]=max0;out[7*i+6]=max1;
}
''', 'stats', options=('--fmad=false',))


def trace_stats_cuda(traces):
    if not traces:
        return cp.empty((0,7),dtype=cp.float64)
    arrays=[np.asarray(t,dtype=np.float64) for t in traces]
    if any(t.ndim!=2 or t.shape[1]!=2 or not len(t) for t in arrays):
        raise ValueError('Nonempty N by 2 traces required')
    bounds=np.r_[np.int64(0),np.cumsum([len(t) for t in arrays],dtype=np.int64)]
    points=cp.asarray(np.concatenate(arrays))
    stats=cp.empty((len(traces),7),dtype=cp.float64)
    _STATS(((len(traces)+127)//128,), (128,),
           (points,cp.asarray(bounds),stats,np.int32(len(traces))))
    return stats


def build_node_features_cuda(traces, normalized_traces, branch_counts, widths_mm, mm_per_px):
    """Same formulas as graph_core.build_node_features, evaluated with CuPy."""
    n=len(traces)
    if not n:
        return np.empty((0,NODE_FEATURE_COUNT),np.float32),list(NODE_FEATURE_NAMES)
    inputs=node_feature_inputs(traces,normalized_traces,mm_per_px)
    x=node_feature_math(inputs,branch_counts,widths_mm,cp)
    if x.shape[1]!=NODE_FEATURE_COUNT or not bool(cp.isfinite(x).all()):
        raise ValueError('Invalid CUDA node features')
    return cp.asnumpy(x),list(NODE_FEATURE_NAMES)


def edge_attributes_cuda(inputs, mm_per_px):
    """Same 14 edge formulas as edge_construction.edge_attribute_math, with CuPy."""
    from .edge_construction import edge_attribute_math
    attr=edge_attribute_math(inputs,mm_per_px,cp)
    if not bool(cp.isfinite(attr).all()):
        raise ValueError('Non-finite CUDA edge features')
    return cp.asnumpy(attr)


def inspection_geometry_cuda(traces, edge_index):
    """CUDA degree counts and display bounds; original midpoint sampling."""
    stats=trace_stats_cuda(traces)
    low=cp.asnumpy(stats[:,3:5].min(axis=0))
    high=cp.asnumpy(stats[:,5:7].max(axis=0))
    ei=cp.asarray(edge_index)
    keep=cp.asnumpy(cp.flatnonzero(ei[0]<ei[1]))
    degree=cp.bincount(ei.ravel(),minlength=len(traces))
    isolated=cp.asnumpy(cp.flatnonzero(degree==0)).tolist()
    centers=np.asarray([sample(t,3)[1] for t in traces])
    return centers,keep,isolated,low,high
