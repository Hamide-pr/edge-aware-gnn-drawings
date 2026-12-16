"""GPU (CuPy) implementation of the thinning algorithm of Gramblicka and Vasky."""
import warnings
import numpy as np

try:
    import cupy as cp
except ImportError as exc:
    raise ImportError(
        'GPU thinning requires CuPy (see README.md).'
    ) from exc


_CUDA = r'''
extern "C" __global__ void mj_step(
    const unsigned char* src, unsigned char* dst,
    const long long rows, const long long cols, const int mode,
    int* changed)
{
    __shared__ int block_changed;
    if (threadIdx.x == 0) block_changed = 0;
    __syncthreads();
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long count = rows * cols;
    bool erase = false;
    if (k < count) {
        const long long y = k / cols;
        const long long x = k - y * cols;
        const int border = mode == 3 ? 2 : 1;
        if (src[k] == 1 && y >= border && y < rows-border &&
                              x >= border && x < cols-border) {
            const int p2 = src[k-cols];
            const int p3 = src[k-cols+1];
            const int p4 = src[k+1];
            const int p5 = src[k+cols+1];
            const int p6 = src[k+cols];
            const int p7 = src[k+cols-1];
            const int p8 = src[k-1];
            const int p9 = src[k-cols-1];
            if (mode == 0 || mode == 1) {
                const int B = p2+p3+p4+p5+p6+p7+p8+p9;
                const int A = (!p2 && p3) + (!p3 && p4) +
                              (!p4 && p5) + (!p5 && p6) +
                              (!p6 && p7) + (!p7 && p8) +
                              (!p8 && p9) + (!p9 && p2);
                if (mode == 0)
                    erase = B >= 2 && B <= 6 && A == 1 &&
                            p2*p4*p6 == 0 && p4*p6*p8 == 0;
                else
                    erase = B >= 3 && B <= 6 && A == 1 &&
                            p2*p4*p8 == 0 && p2*p6*p8 == 0;
            } else if (mode == 2) {
                erase = (p9 && p8 && p6 && !p3) ||
                        (p3 && p4 && p6 && !p9) ||
                        (p5 && p6 && p8 && !p3) ||
                        (p4 && p6 && p7 && !p9);
            } else {
                const int p11 = src[k-2*cols];
                const int p15 = src[k+2];
                const int p19 = src[k+2*cols];
                const int p23 = src[k-2];
                // Original code combines all four patterns in ONE update.
                erase = (!p11 && p2 && p4 && !p15 && !p7) ||
                        (!p15 && p4 && p6 && !p19 && !p9) ||
                        (!p19 && p6 && p8 && !p23 && !p3) ||
                        (!p23 && p8 && p2 && !p11 && !p5);
            }
        }
        // Separate source/destination preserves simultaneous deletion semantics.
        dst[k] = erase ? 0 : src[k];
        if (erase) atomicExch(&block_changed, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0 && block_changed) atomicExch(changed, 1);
}
'''

_kernel = None


def gpu_info(device_id=0):
    """Fail explicitly when CUDA is unavailable; never silently use the CPU."""
    try:
        count = cp.cuda.runtime.getDeviceCount()
        if not 0 <= device_id < count:
            raise RuntimeError(f'CUDA device {device_id} unavailable; found {count}.')
        with cp.cuda.Device(device_id):
            properties = cp.cuda.runtime.getDeviceProperties(device_id)
            free, total = cp.cuda.runtime.memGetInfo()
        name = properties['name']
        if isinstance(name, bytes):
            name = name.decode('utf-8', errors='replace')
        return dict(device=device_id, name=name, free_bytes=int(free),
                    total_bytes=int(total))
    except Exception as exc:
        raise RuntimeError('CUDA GPU initialization failed. Check CuPy installation '
                           'and the NVIDIA driver. No CPU fallback was used.') from exc


def MJ_thinning(image, max_iter_pass1=1000, max_iter_pass2=1000,
                max_iter_pass3=1000, device_id=0):
    """Thin a binary image (1 = ink) to a one-pixel-wide skeleton."""
    global _kernel
    binary = np.ascontiguousarray(np.asarray(image) > 0, dtype=np.uint8)
    if binary.ndim != 2:
        raise ValueError('MJ thinning expects a 2D image.')
    rows, cols = binary.shape
    info = gpu_info(device_id)
    if rows < 3 or cols < 3:
        return binary
    limits = (max_iter_pass1, max_iter_pass2, max_iter_pass3)
    if any(not isinstance(v, (int, np.integer)) or v < 0 for v in limits):
        raise ValueError('Iteration limits must be nonnegative integers.')
    with cp.cuda.Device(device_id):
        required = 2 * binary.nbytes + 4
        if required > info['free_bytes']:
            raise MemoryError(f'Thinning needs at least {required/2**20:.0f} MiB '
                              f'of free GPU memory; available '
                              f'{info["free_bytes"]/2**20:.0f} MiB.')
        if _kernel is None:
            _kernel = cp.RawKernel(_CUDA, 'mj_step', options=('--std=c++11',))
        src = cp.asarray(binary)
        dst = cp.empty_like(src)
        changed = cp.zeros(1, dtype=cp.int32)
        blocks = ((binary.size + 255)//256,)

        for pass_number, (modes, cap) in enumerate(
                zip(((0, 1), (2,), (3,)), limits), start=1):
            last_changed = False
            iterations = 0
            for iteration in range(cap):
                changed.fill(0)
                for mode in modes:
                    _kernel(blocks, (256,), (src, dst, np.int64(rows),
                            np.int64(cols), np.int32(mode), changed))
                    src, dst = dst, src
                last_changed = bool(changed.get()[0])
                iterations = iteration + 1
                if not last_changed:
                    break
            print(f'MJ GPU pass {pass_number}: {iterations} iterations', flush=True)
            if last_changed:
                warnings.warn(f'MJ pass {pass_number} reached its iteration cap '
                              'before convergence, as allowed by the original code.',
                              RuntimeWarning)
        return cp.asnumpy(src)
