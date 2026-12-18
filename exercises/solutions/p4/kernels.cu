// Phase 4 CUDA kernels in one file, one mode per topic. UNTESTED: written without access to an
// NVIDIA GPU. Every mode checks its result against a CPU reference and prints PASS or FAIL, so
// your first run tells you whether it works on your machine.
//
// Build: nvcc -O3 -arch=sm_89 kernels.cu -lcublas -o kernels   (sm_80 A100, sm_89 L4/RTX 4090, sm_90 H100)
// Run:   ./kernels saxpy | transpose | reduce | softmax | matmul | gemv8 | all
//
//   saxpy      Day 97   effective bandwidth, coalesced versus strided
//   transpose  Day 100  naive, shared-memory tile, padded tile (bank conflicts)
//   reduce     Day 101  shared-memory tree versus warp shuffles
//   softmax    Day 102  one block per row, online max/sum, block reduction
//   matmul     Day 106-109  naive, shared-memory tiled, cuBLAS
//   gemv8      Day 120  INT8 weights with per-row scales versus FP32 GEMV, one warp per row
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static bool check(const char* what, double err, double tol) {
    printf("  %s: max error %.3e (tolerance %.1e) %s\n", what, err, tol, err <= tol ? "PASS" : "FAIL");
    return err <= tol;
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
    for (int i = 0; i < n; ++i) err = std::max(err, (double)std::fabs(out[i] - (0.5f * hx[i] + hy[i])));
    CK(cudaFree(x));
    CK(cudaFree(y));
    return check("saxpy vs CPU", err, 1e-6);
}

// ------------------------------------------------------------------ transpose (Day 100)
constexpr int TILE = 32, ROWS = 8;  // 32x8 threads, each handles 4 elements of a 32x32 tile

__global__ void copy_tile(float* out, const float* in, int n) {
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS) out[(size_t)(y + j) * n + x] = in[(size_t)(y + j) * n + x];
}

__global__ void transpose_naive(float* out, const float* in, int n) {
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS) out[(size_t)x * n + (y + j)] = in[(size_t)(y + j) * n + x];  // strided writes
}

template <int PAD>
__global__ void transpose_smem(float* out, const float* in, int n) {
    __shared__ float t[TILE][TILE + PAD];
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS) t[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * n + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;  // swap block coordinates; keep threadIdx.x on the fast axis
    y = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS) out[(size_t)(y + j) * n + x] = t[threadIdx.x][threadIdx.y + j];  // column read of the tile
}

static bool run_transpose() {
    printf("transpose (8 bytes per element: one read, one write)\n");
    const int n = 8192;
    auto h = randv((size_t)n * n, 3);
    float* in = to_device(h);
    float* out;
    CK(cudaMalloc(&out, (size_t)n * n * 4));
    dim3 grid(n / TILE, n / TILE), block(TILE, ROWS);
    double bytes = 8.0 * n * n;
    report("copy (upper bound)", bench_ms([&] { copy_tile<<<grid, block>>>(out, in, n); }), bytes);
    report("naive", bench_ms([&] { transpose_naive<<<grid, block>>>(out, in, n); }), bytes);
    report("shared tile [32][32]", bench_ms([&] { transpose_smem<0><<<grid, block>>>(out, in, n); }), bytes);
    report("shared tile [32][33] padded", bench_ms([&] { transpose_smem<1><<<grid, block>>>(out, in, n); }), bytes);
    auto o = to_host(out, (size_t)n * n);
    double err = 0;
    for (int r = 0; r < n; r += 97)
        for (int c = 0; c < n; c += 89) err = std::max(err, (double)std::fabs(o[(size_t)c * n + r] - h[(size_t)r * n + c]));
    CK(cudaFree(in));
    CK(cudaFree(out));
    return check("padded transpose vs CPU (sampled)", err, 0);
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

static bool run_reduce() {
    printf("reduce (sum of 2^26 floats, 4 bytes per element)\n");
    const int n = 1 << 26;
    auto h = randv(n, 4, 0.f, 1.f);
    float* in = to_device(h);
    float* out;
    CK(cudaMalloc(&out, 4));
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int bs = 256, gs = sms * 4;
    report("shared-memory tree", bench_ms([&] {
               cudaMemsetAsync(out, 0, 4);
               reduce_smem<<<gs, bs, bs * 4>>>(in, out, n);
           }),
           4.0 * n);
    report("warp shuffle", bench_ms([&] {
               cudaMemsetAsync(out, 0, 4);
               reduce_shfl<<<gs, bs>>>(in, out, n);
           }),
           4.0 * n);
    float got = to_host(out, 1)[0];
    double ref = 0;
    for (float v : h) ref += v;
    CK(cudaFree(in));
    CK(cudaFree(out));
    // float atomics run in a nondeterministic order: compare with a relative tolerance
    return check("shuffle sum vs CPU double (relative)", std::fabs(got - ref) / ref, 1e-4);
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

static bool run_softmax() {
    printf("softmax over rows (minimum traffic 8 bytes per element; this kernel reads twice)\n");
    const int rows = 4096, cols = 4096;
    auto h = randv((size_t)rows * cols, 5, -10.f, 10.f);
    float* x = to_device(h);
    float* y;
    CK(cudaMalloc(&y, h.size() * 4));
    float ms = bench_ms([&] { softmax_rows<<<rows, 256>>>(x, y, cols); });
    report("online softmax, 1 block/row", ms, 8.0 * rows * cols);
    auto o = to_host(y, h.size());
    double err = 0;
    for (int r = 0; r < rows; r += 31) {
        const float* in = &h[(size_t)r * cols];
        double m = *std::max_element(in, in + cols), s = 0;
        for (int c = 0; c < cols; ++c) s += std::exp(in[c] - m);
        for (int c = 0; c < cols; ++c) err = std::max(err, std::fabs(o[(size_t)r * cols + c] - std::exp(in[c] - m) / s));
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
    return check("softmax vs CPU double (sampled rows)", err, 1e-6);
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

static bool run_matmul() {
    const int N = 4096;  // must be a multiple of 32
    printf("matmul %d x %d x %d, fp32 (2*N^3 FLOPs)\n", N, N, N);
    auto hA = randv((size_t)N * N, 6), hB = randv((size_t)N * N, 7);
    float *A = to_device(hA), *B = to_device(hB), *C, *Cref;
    CK(cudaMalloc(&C, (size_t)N * N * 4));
    CK(cudaMalloc(&Cref, (size_t)N * N * 4));
    double flops = 2.0 * N * N * N, bytes = 12.0 * N * N;
    dim3 b(32, 32), g(N / 32, N / 32);
    report("naive", bench_ms([&] { mm_naive<<<g, b>>>(N, A, B, C); }, 3), bytes, flops);
    report("shared-memory tiled (32)", bench_ms([&] { mm_tiled<32><<<g, b>>>(N, A, B, C); }, 5), bytes, flops);
    cublasHandle_t h;
    cublasCreate(&h);
    const float one = 1.f, zero = 0.f;
    // cuBLAS is column-major. Row-major C = A*B is column-major C^T = B^T * A^T, so swap A and B.
    report("cuBLAS sgemm", bench_ms([&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, B, N, A, N, &zero, Cref, N); }, 5),
           bytes, flops);
    auto c = to_host(C, (size_t)N * N), cr = to_host(Cref, (size_t)N * N);
    double err = 0, spot = 0;
    for (size_t i = 0; i < c.size(); i += 4099) err = std::max(err, (double)std::fabs(c[i] - cr[i]));
    std::mt19937 rng(8);
    for (int t = 0; t < 16; ++t) {  // independent CPU check of a few entries in double
        int r = rng() % N, col = rng() % N;
        double s = 0;
        for (int k = 0; k < N; ++k) s += (double)hA[(size_t)r * N + k] * hB[(size_t)k * N + col];
        spot = std::max(spot, std::fabs(s - cr[(size_t)r * N + col]));
    }
    cublasDestroy(h);
    for (float* p : {A, B, C, Cref}) CK(cudaFree(p));
    bool ok = check("tiled vs cuBLAS (sampled)", err, 1e-2);  // fp32 sums of 4096 terms differ by order
    // cuBLAS may use TF32 tensor cores for fp32 if allowed; then this tolerance must be larger.
    return check("cuBLAS vs CPU double (16 entries)", spot, 1e-2) && ok;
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
        num += (a[r] - b[r]) * (a[r] - b[r]);
        den += a[r] * a[r];
    }
    for (int r = 0; r < R; r += 257) {  // fp32 kernel against a CPU double dot product
        double ref = 0;
        for (int c = 0; c < Cn; ++c) ref += (double)hW[(size_t)r * Cn + c] * hx[c];
        err32 = std::max(err32, std::fabs(ref - a[r]));
    }
    CK(cudaFree(W)); CK(cudaFree(x)); CK(cudaFree(s)); CK(cudaFree(y)); CK(cudaFree(y8)); CK(cudaFree(Q));
    bool ok = check("fp32 GEMV vs CPU double (sampled)", err32, 1e-3);
    return check("int8 vs fp32 relative output error", std::sqrt(num / den), 2e-2) && ok;
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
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
    printf("%s\n", ok ? "ALL PASS" : "SOME CHECKS FAILED");
    return ok ? 0 : 1;
}
