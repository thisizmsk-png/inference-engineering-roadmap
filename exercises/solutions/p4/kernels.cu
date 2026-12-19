// Phase 4 CUDA kernels in one file, one mode per topic. UNTESTED: written without access to an
// NVIDIA GPU. Every mode checks its result against a CPU reference and prints PASS or FAIL, so
// your first run tells you whether it works on your machine.
//
// Build: nvcc -O3 -arch=sm_89 kernels.cu -lcublas -o kernels   (sm_80 A100, sm_89 L4/RTX 4090, sm_90 H100)
// Run:   ./kernels saxpy | transpose | reduce | softmax | matmul | gemv8 | inject | all
//         Exit status 0 only if every check passes; an unknown mode exits 2.
//
//   saxpy      Day 97   effective bandwidth, coalesced versus strided
//   transpose  Day 100  naive, shared-memory tile, padded tile (bank conflicts)
//   reduce     Day 101  shared-memory tree versus warp shuffles
//   softmax    Day 102  one block per row, online max/sum, block reduction
//   matmul     Day 106-109  naive, shared-memory tiled, cuBLAS
//   gemv8      Day 120  INT8 weights with per-row scales versus FP32 GEMV, one warp per row
//   inject     harness self-test: a wrong transpose, a NaN and a naive matmul missing one k term must FAIL
//
// Every variant (transpose, reduce and each of naive, tiled and cuBLAS matmul) is checked right
// after it runs, on an output buffer poisoned with NaN first, so one variant can never pass on
// another's result. Transpose and reduce also run a size that is not a multiple of the tile or
// block, which exercises the bounds guards.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));       \
            exit(1);                                                                          \
        }                                                                                     \
    } while (0)

// Kernel launches are asynchronous: time them with events on the GPU, never with a CPU clock
// around the launch alone. Warm up once, then report the best of `reps`.
template <class F>
static float bench_ms(F launch, int reps = 20) {
    launch();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    float best = 1e30f;
    for (int i = 0; i < reps; ++i) {
        CK(cudaEventRecord(a));
        launch();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms);
    }
    CK(cudaGetLastError());
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return best;
}

static void report(const char* name, float ms, double bytes, double flops = 0) {
    printf("  %-28s %8.3f ms  %7.1f GB/s", name, ms, bytes / (ms * 1e-3) / 1e9);
    if (flops > 0) printf("  %8.1f GFLOP/s", flops / (ms * 1e-3) / 1e9);
    printf("\n");
}

// Fold one comparison into a running max error. A non-finite value makes the error infinite:
// std::max(err, NaN) silently keeps err, so a kernel writing NaN would otherwise pass.
static void acc_err(double& err, double got, double ref) {
    double e = std::fabs(got - ref);
    err = (std::isfinite(got) && std::isfinite(e)) ? std::max(err, e) : INFINITY;
}

static bool check(const char* what, double err, double tol) {
    bool ok = std::isfinite(err) && err <= tol;
    printf("  %s: max error %.3e (tolerance %.1e) %s\n", what, err, tol, ok ? "PASS" : "FAIL");
    return ok;
}

static std::vector<float> randv(size_t n, unsigned seed, float lo = -1.f, float hi = 1.f) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

template <class T>
static T* to_device(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
static std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// ------------------------------------------------------------------ saxpy (Day 97)
__global__ void saxpy(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

// Same work, but neighbouring threads touch elements `stride` apart. With n a power of two and
// an odd stride, i -> i*stride mod n is a permutation, so every element is still updated once.
__global__ void saxpy_strided(int n, float a, const float* __restrict__ x, float* __restrict__ y, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = (int)(((long long)i * stride) & (n - 1));
        y[j] = a * x[j] + y[j];
    }
}

static bool run_saxpy() {
    printf("saxpy (y = a*x + y, 12 bytes per element)\n");
    const int n = 1 << 26;
    auto hx = randv(n, 1), hy = randv(n, 2);
    float *x = to_device(hx), *y = to_device(hy);
    int bs = 256, gs = (n + bs - 1) / bs;
    float ms = bench_ms([&] { saxpy<<<gs, bs>>>(n, 0.5f, x, y); });
    report("coalesced", ms, 12.0 * n);
    float ms2 = bench_ms([&] { saxpy_strided<<<gs, bs>>>(n, 0.5f, x, y, 33); });
    report("stride 33 (uncoalesced)", ms2, 12.0 * n);
    // correctness: one launch from fresh data
    CK(cudaMemcpy(y, hy.data(), n * 4, cudaMemcpyHostToDevice));
    saxpy<<<gs, bs>>>(n, 0.5f, x, y);
    auto out = to_host(y, n);
    double err = 0;
    for (int i = 0; i < n; ++i) acc_err(err, out[i], 0.5f * hx[i] + hy[i]);
    CK(cudaFree(x));
    CK(cudaFree(y));
    return check("saxpy vs CPU", err, 1e-6);
}

// ------------------------------------------------------------------ transpose (Day 100)
constexpr int TILE = 32, ROWS = 8;  // 32x8 threads, each handles 4 elements of a 32x32 tile

// Every kernel guards x < n and y + j < n, so n need not be a multiple of TILE.
__global__ void copy_tile(float* out, const float* in, int n) {
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) out[(size_t)(y + j) * n + x] = in[(size_t)(y + j) * n + x];
}

__global__ void transpose_naive(float* out, const float* in, int n) {
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) out[(size_t)x * n + (y + j)] = in[(size_t)(y + j) * n + x];  // strided writes
}

template <int PAD>
__global__ void transpose_smem(float* out, const float* in, int n) {
    __shared__ float t[TILE][TILE + PAD];
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) t[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * n + x];
    __syncthreads();  // outside the guard: every thread of the block must reach it
    x = blockIdx.y * TILE + threadIdx.x;  // swap block coordinates; keep threadIdx.x on the fast axis
    y = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < n && y + j < n) out[(size_t)(y + j) * n + x] = t[threadIdx.x][threadIdx.y + j];  // column read of the tile
}

// Full CPU comparison. transposed=false checks a plain copy (the bandwidth upper bound).
static double transpose_err(const std::vector<float>& h, const float* out, int n, bool transposed) {
    auto o = to_host(out, (size_t)n * n);
    double err = 0;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) acc_err(err, o[(size_t)c * n + r], transposed ? h[(size_t)r * n + c] : h[(size_t)c * n + r]);
    return err;
}

static bool run_transpose_n(int n, bool timed) {
    auto h = randv((size_t)n * n, 3);
    float* in = to_device(h);
    float* out;
    CK(cudaMalloc(&out, (size_t)n * n * 4));
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE), block(TILE, ROWS);
    double bytes = 8.0 * n * n;
    bool ok = true;
    auto variant = [&](const char* name, bool transposed, auto launch) {
        CK(cudaMemset(out, 0xFF, (size_t)n * n * 4));  // all-ones bytes are NaN: unwritten entries fail
        if (timed) report(name, bench_ms(launch), bytes);
        else { launch(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
        char what[96];
        snprintf(what, sizeof what, "%s, n=%d, vs CPU (every entry)", name, n);
        ok &= check(what, transpose_err(h, out, n, transposed), 0);
    };
    variant("copy (upper bound)", false, [&] { copy_tile<<<grid, block>>>(out, in, n); });
    variant("naive", true, [&] { transpose_naive<<<grid, block>>>(out, in, n); });
    variant("shared tile [32][32]", true, [&] { transpose_smem<0><<<grid, block>>>(out, in, n); });
    variant("shared tile [32][33] padded", true, [&] { transpose_smem<1><<<grid, block>>>(out, in, n); });
    CK(cudaFree(in));
    CK(cudaFree(out));
    return ok;
}

static bool run_transpose() {
    printf("transpose (8 bytes per element: one read, one write)\n");
    bool ok = run_transpose_n(8192, true);
    return run_transpose_n(1000, false) && ok;  // 1000 is not a multiple of 32: tests the guards
}

// ------------------------------------------------------------------ reduce (Day 101)
__global__ void reduce_smem(const float* in, float* out, int n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) v += in[i];  // grid-stride
    s[tid] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (tid < k) s[tid] += s[tid + k];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
}

__global__ void reduce_shfl(const float* in, float* out, int n) {
    __shared__ float w[32];
    float v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) v += in[i];
    v = warp_sum(v);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) w[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = lane < (int)(blockDim.x >> 5) ? w[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) atomicAdd(out, v);
    }
}

static bool run_reduce_n(int n, bool timed) {
    auto h = randv(n, 4, 0.f, 1.f);
    float* in = to_device(h);
    float* out;
    CK(cudaMalloc(&out, 4));
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int bs = 256, gs = sms * 4;
    double ref = 0;
    for (float v : h) ref += v;
    bool ok = true;
    auto variant = [&](const char* name, auto launch) {
        auto once = [&] {
            CK(cudaMemsetAsync(out, 0, 4));
            launch();
        };
        CK(cudaMemset(out, 0xFF, 4));
        if (timed) report(name, bench_ms(once), 4.0 * n);
        else { once(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
        double err = 0;
        acc_err(err, to_host(out, 1)[0] / ref, 1.0);  // relative error, NaN-safe
        char what[96];
        snprintf(what, sizeof what, "%s, n=%d, vs CPU double (relative)", name, n);
        // float atomics run in a nondeterministic order: compare with a relative tolerance
        ok &= check(what, err, 1e-4);
    };
    variant("shared-memory tree", [&] { reduce_smem<<<gs, bs, bs * 4>>>(in, out, n); });
    variant("warp shuffle", [&] { reduce_shfl<<<gs, bs>>>(in, out, n); });
    CK(cudaFree(in));
    CK(cudaFree(out));
    return ok;
}

static bool run_reduce() {
    printf("reduce (sum of floats in [0, 1), 4 bytes per element)\n");
    bool ok = run_reduce_n(1 << 26, true);
    return run_reduce_n(1000003, false) && ok;  // not a multiple of the block or grid size
}

static bool run_inject_matmul();  // defined after the matmul kernels

// The harness must reject wrong answers. Returns true when every injected fault is caught.
static bool run_inject() {
    printf("inject (each check below is EXPECTED to FAIL)\n");
    const int n = 1000;
    auto h = randv((size_t)n * n, 11);
    float* in = to_device(h);
    float* out;
    CK(cudaMalloc(&out, (size_t)n * n * 4));
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE), block(TILE, ROWS);
    copy_tile<<<grid, block>>>(out, in, n);  // a "transpose" that forgot to transpose
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    bool caught_wrong = !check("copy kernel passed off as a transpose", transpose_err(h, out, n, true), 0);
    double err = 0;
    acc_err(err, NAN, 1.0);
    bool caught_nan = !check("a NaN output", err, 1e-4);
    CK(cudaFree(in));
    CK(cudaFree(out));
    bool caught_mm = run_inject_matmul();
    bool all = caught_wrong && caught_nan && caught_mm;
    printf("  injected faults detected: %s\n", all ? "PASS" : "FAIL");
    return all;
}

// ------------------------------------------------------------------ softmax (Days 102, 104)
__device__ __forceinline__ void merge_ml(float& m, float& l, float m2, float l2) {
    float M = fmaxf(m, m2);
    if (M == -INFINITY) return;  // both empty
    l = l * __expf(m - M) + l2 * __expf(m2 - M);
    m = M;
}

// One block per row. Pass 1: each thread keeps an online (max, sum) over its strided elements.
// The (m, l) pairs are merged across the warp with shuffles, then across warps in shared memory.
// Pass 2: write exp(x - m) / l. Global traffic: the row is read twice and written once.
__global__ void softmax_rows(const float* __restrict__ x, float* __restrict__ y, int cols) {
    const float* r = x + (size_t)blockIdx.x * cols;
    float* o = y + (size_t)blockIdx.x * cols;
    float m = -INFINITY, l = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = r[c], M = fmaxf(m, v);
        l = l * __expf(m - M) + __expf(v - M);
        m = M;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m, off), l2 = __shfl_down_sync(0xffffffffu, l, off);
        merge_ml(m, l, m2, l2);
    }
    __shared__ float sm[32], sl[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) { sm[wid] = m; sl[wid] = l; }
    __syncthreads();
    if (wid == 0) {
        m = lane < nw ? sm[lane] : -INFINITY;
        l = lane < nw ? sl[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) {
            float m2 = __shfl_down_sync(0xffffffffu, m, off), l2 = __shfl_down_sync(0xffffffffu, l, off);
            merge_ml(m, l, m2, l2);
        }
        if (lane == 0) { sm[0] = m; sl[0] = l; }
    }
    __syncthreads();
    m = sm[0];
    float inv = 1.f / sl[0];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) o[c] = __expf(r[c] - m) * inv;
}

static bool run_softmax_shape(int rows, int cols, bool timed) {
    auto h = randv((size_t)rows * cols, 5, -10.f, 10.f);
    float* x = to_device(h);
    float* y;
    CK(cudaMalloc(&y, h.size() * 4));
    CK(cudaMemset(y, 0xFF, h.size() * 4));  // NaN: an unwritten entry fails the check
    if (timed) report("online softmax, 1 block/row", bench_ms([&] { softmax_rows<<<rows, 256>>>(x, y, cols); }), 8.0 * rows * cols);
    else { softmax_rows<<<rows, 256>>>(x, y, cols); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
    auto o = to_host(y, h.size());
    double err = 0;
    int step = rows > 64 ? 31 : 1;  // the big shape samples rows; small shapes check every row
    for (int r = 0; r < rows; r += step) {
        const float* in = &h[(size_t)r * cols];
        double m = *std::max_element(in, in + cols), s = 0;
        for (int c = 0; c < cols; ++c) s += std::exp(in[c] - m);
        for (int c = 0; c < cols; ++c) acc_err(err, o[(size_t)r * cols + c], std::exp(in[c] - m) / s);
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
    char what[96];
    snprintf(what, sizeof what, "softmax %d x %d vs CPU double", rows, cols);
    return check(what, err, 1e-6);
}

static bool run_softmax() {
    printf("softmax over rows (minimum traffic 8 bytes per element; this kernel reads twice)\n");
    bool ok = run_softmax_shape(4096, 4096, true);
    // widths that are 1, smaller than a warp, not a power of two, and one past a power of two
    for (int cols : {1, 31, 1000, 4097}) ok &= run_softmax_shape(64, cols, false);
    return ok;
}

// ------------------------------------------------------------------ matmul (Days 106-109)
__global__ void mm_naive(int N, const float* A, const float* B, float* C) {
    int r = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N && c < N) {
        float s = 0;
        for (int k = 0; k < N; ++k) s += A[(size_t)r * N + k] * B[(size_t)k * N + c];
        C[(size_t)r * N + c] = s;
    }
}

template <int T>
__global__ void mm_tiled(int N, const float* A, const float* B, float* C) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int r = blockIdx.y * T + ty, c = blockIdx.x * T + tx;
    float s = 0;
    for (int k0 = 0; k0 < N; k0 += T) {
        As[ty][tx] = A[(size_t)r * N + k0 + tx];  // each element of A and B is loaded once per tile...
        Bs[ty][tx] = B[(size_t)(k0 + ty) * N + c];
        __syncthreads();
        for (int k = 0; k < T; ++k) s += As[ty][k] * Bs[k][tx];  // ...and reused T times from shared memory
        __syncthreads();
    }
    C[(size_t)r * N + c] = s;
}

// Deliberately wrong naive matmul for the inject self-test: it drops the last k term.
__global__ void mm_naive_broken(int N, const float* A, const float* B, float* C) {
    int r = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N && c < N) {
        float s = 0;
        for (int k = 0; k < N - 1; ++k) s += A[(size_t)r * N + k] * B[(size_t)k * N + c];
        C[(size_t)r * N + c] = s;
    }
}

// Max error of an N x N device result against a CPU double reference, on `samples` random
// entries (every entry when samples <= 0). Any non-finite entry anywhere, for example one the
// kernel never wrote over the NaN poison, makes the error infinite.
static double mm_cpu_err(const float* dC, const std::vector<float>& hA, const std::vector<float>& hB, int N,
                         int samples, unsigned seed) {
    auto c = to_host(dC, (size_t)N * N);
    for (float v : c)
        if (!std::isfinite(v)) return INFINITY;
    double err = 0;
    std::mt19937 rng(seed);
    long total = samples > 0 ? samples : (long)N * N;
    for (long t = 0; t < total; ++t) {
        int r = samples > 0 ? (int)(rng() % N) : (int)(t / N), col = samples > 0 ? (int)(rng() % N) : (int)(t % N);
        double s = 0;
        for (int k = 0; k < N; ++k) s += (double)hA[(size_t)r * N + k] * hB[(size_t)k * N + col];
        acc_err(err, c[(size_t)r * N + col], s);
    }
    return err;
}

static bool run_matmul() {
    const int N = 4096;  // must be a multiple of 32
    printf("matmul %d x %d x %d, fp32 (2*N^3 FLOPs)\n", N, N, N);
    auto hA = randv((size_t)N * N, 6), hB = randv((size_t)N * N, 7);
    float *A = to_device(hA), *B = to_device(hB), *C;
    CK(cudaMalloc(&C, (size_t)N * N * 4));
    double flops = 2.0 * N * N * N, bytes = 12.0 * N * N;
    dim3 b(32, 32), g(N / 32, N / 32);
    cublasHandle_t h;
    cublasCreate(&h);
    const float one = 1.f, zero = 0.f;
    bool ok = true;
    // Each variant gets a freshly poisoned C and is checked before the next one runs, so no
    // variant can pass on another's output.
    auto variant = [&](const char* name, int reps, auto launch) {
        CK(cudaMemset(C, 0xFF, (size_t)N * N * 4));  // all-ones bytes are NaN: unwritten entries fail
        report(name, bench_ms(launch, reps), bytes, flops);
        char what[96];
        snprintf(what, sizeof what, "%s vs CPU double (64 entries)", name);
        ok &= check(what, mm_cpu_err(C, hA, hB, N, 64, 8), 1e-2);  // fp32 sums of 4096 terms
    };
    variant("naive", 3, [&] { mm_naive<<<g, b>>>(N, A, B, C); });
    variant("shared-memory tiled (32)", 5, [&] { mm_tiled<32><<<g, b>>>(N, A, B, C); });
    // cuBLAS is column-major. Row-major C = A*B is column-major C^T = B^T * A^T, so swap A and B.
    // cuBLAS may use TF32 tensor cores for fp32 if allowed; then this tolerance must be larger.
    variant("cuBLAS sgemm", 5, [&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, B, N, A, N, &zero, C, N); });
    cublasDestroy(h);
    for (float* p : {A, B, C}) CK(cudaFree(p));
    return ok;
}

// Regression for the matmul check itself: a naive kernel that drops one k term must FAIL every-
// entry comparison at N = 256, while the correct naive kernel on the same inputs must PASS.
static bool run_inject_matmul() {
    const int N = 256;
    auto hA = randv((size_t)N * N, 12), hB = randv((size_t)N * N, 13);
    float *A = to_device(hA), *B = to_device(hB), *C;
    CK(cudaMalloc(&C, (size_t)N * N * 4));
    dim3 b(32, 32), g(N / 32, N / 32);
    auto run = [&](auto launch) {
        CK(cudaMemset(C, 0xFF, (size_t)N * N * 4));
        launch();
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        return mm_cpu_err(C, hA, hB, N, 0, 0);
    };
    bool caught = !check("naive matmul missing its last k term", run([&] { mm_naive_broken<<<g, b>>>(N, A, B, C); }), 1e-3);
    printf("  control (expected to PASS):\n");
    bool control = check("correct naive matmul, n=256, every entry", run([&] { mm_naive<<<g, b>>>(N, A, B, C); }), 1e-3);
    for (float* p : {A, B, C}) CK(cudaFree(p));
    return caught && control;
}

// ------------------------------------------------------------------ gemv8 (Day 120)
// One warp per output row. Lanes read consecutive 4-element chunks, so a warp reads 128 bytes of
// int8 weights (512 bytes of fp32) per step: fully coalesced. Requires cols % 4 == 0.
__global__ void gemv_f32(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int R, int Cn) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= R) return;  // whole warp exits together: row is uniform within a warp
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * Cn);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0;
    for (int i = lane; i < Cn / 4; i += 32) {
        float4 w = w4[i], v = x4[i];
        acc += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void gemv_i8(const int8_t* __restrict__ W, const float* __restrict__ scale, const float* __restrict__ x,
                        float* __restrict__ y, int R, int Cn) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= R) return;
    const char4* w4 = reinterpret_cast<const char4*>(W + (size_t)row * Cn);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0;
    for (int i = lane; i < Cn / 4; i += 32) {
        char4 w = w4[i];
        float4 v = x4[i];
        acc += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc * scale[row];  // per-row scale applied once
}

static bool run_gemv8() {
    const int R = 8192, Cn = 8192;
    printf("GEMV %d x %d: fp32 weights versus int8 weights with per-row scales\n", R, Cn);
    auto hW = randv((size_t)R * Cn, 9, -0.05f, 0.05f), hx = randv(Cn, 10);
    std::vector<int8_t> hQ((size_t)R * Cn);
    std::vector<float> hs(R);
    for (int r = 0; r < R; ++r) {
        float amax = 0;
        for (int c = 0; c < Cn; ++c) amax = std::max(amax, std::fabs(hW[(size_t)r * Cn + c]));
        hs[r] = amax > 0 ? amax / 127.f : 1.f;
        for (int c = 0; c < Cn; ++c) hQ[(size_t)r * Cn + c] = (int8_t)std::lrint(hW[(size_t)r * Cn + c] / hs[r]);
    }
    float *W = to_device(hW), *x = to_device(hx), *s = to_device(hs), *y, *y8;
    int8_t* Q = to_device(hQ);
    CK(cudaMalloc(&y, R * 4));
    CK(cudaMalloc(&y8, R * 4));
    int bs = 256, gs = (R * 32 + bs - 1) / bs;
    report("fp32 weights", bench_ms([&] { gemv_f32<<<gs, bs>>>(W, x, y, R, Cn); }), 4.0 * R * Cn);
    report("int8 weights", bench_ms([&] { gemv_i8<<<gs, bs>>>(Q, s, x, y8, R, Cn); }), 1.0 * R * Cn);
    auto a = to_host(y, R), b = to_host(y8, R);
    double num = 0, den = 0, err32 = 0;
    for (int r = 0; r < R; ++r) {
        if (!std::isfinite(a[r]) || !std::isfinite(b[r])) num = INFINITY;
        num += (a[r] - b[r]) * (a[r] - b[r]);
        den += a[r] * a[r];
    }
    for (int r = 0; r < R; r += 257) {  // fp32 kernel against a CPU double dot product
        double ref = 0;
        for (int c = 0; c < Cn; ++c) ref += (double)hW[(size_t)r * Cn + c] * hx[c];
        acc_err(err32, a[r], ref);
    }
    CK(cudaFree(W)); CK(cudaFree(x)); CK(cudaFree(s)); CK(cudaFree(y)); CK(cudaFree(y8)); CK(cudaFree(Q));
    bool ok = check("fp32 GEMV vs CPU double (sampled)", err32, 1e-3);
    return check("int8 vs fp32 relative output error", std::sqrt(num / den), 2e-2) && ok;
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    const char* modes[] = {"saxpy", "transpose", "reduce", "softmax", "matmul", "gemv8", "inject", "all"};
    if (std::none_of(std::begin(modes), std::end(modes), [&](const char* m) { return mode == m; })) {
        fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
        return 2;
    }
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("device: %s, %d SMs, compute capability %d.%d, %.1f GB\n", p.name, p.multiProcessorCount, p.major, p.minor,
           p.totalGlobalMem / 1e9);
    bool ok = true;
    if (mode == "saxpy" || mode == "all") ok &= run_saxpy();
    if (mode == "transpose" || mode == "all") ok &= run_transpose();
    if (mode == "reduce" || mode == "all") ok &= run_reduce();
    if (mode == "softmax" || mode == "all") ok &= run_softmax();
    if (mode == "matmul" || mode == "all") ok &= run_matmul();
    if (mode == "gemv8" || mode == "all") ok &= run_gemv8();
    if (mode == "inject" || mode == "all") ok &= run_inject();
    printf("%s\n", ok ? "ALL PASS" : "SOME CHECKS FAILED");
    return ok ? 0 : 1;
}
