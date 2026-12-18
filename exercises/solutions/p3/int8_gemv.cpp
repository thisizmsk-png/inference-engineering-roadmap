// P3 milestone 2 (Day 76): weight-only INT8 GEMV with per-row scales vs FP32 GEMV.
//
// Build: clang++ -O3 -march=native -std=c++17 int8_gemv.cpp -o int8_gemv
//        (on Apple silicon use -mcpu=native instead of -march=native)
// Run:   ./int8_gemv [rows cols reps threads]   default 8192 8192 20 1
//
// Expect: on ONE thread int8 is no faster. One core cannot pull enough bytes to
// make the GEMV memory-bound (it is limited by its own load/convert/FMA rate),
// so cutting bytes buys nothing. Add threads until fp32 stops scaling (DRAM is
// now the limit); from there int8 pulls ahead because it moves 4x fewer bytes.
//
// Decode is a GEMV: every weight is read once per token and used for one
// multiply-add. Storing weights as int8 moves 4x fewer bytes than fp32, so a
// memory-bound GEMV should get up to ~4x faster even though it does extra work
// (convert int8 -> float, multiply by a per-row scale once at the end).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;

// y[r] = sum_c W[r][c] * x[c], 8 independent accumulators so the loop is not
// limited by FMA latency (the lesson from the Phase 1 GEMV exercise).
static void gemv_f32(const float* W, const float* x, float* y, int r0, int r1, int C) {
    for (int r = r0; r < r1; ++r) {
        const float* w = W + (size_t)r * C;
        float a[8] = {0};
        int c = 0;
        for (; c + 8 <= C; c += 8)
            for (int k = 0; k < 8; ++k) a[k] += w[c + k] * x[c + k];
        float s = 0;
        for (int k = 0; k < 8; ++k) s += a[k];
        for (; c < C; ++c) s += w[c] * x[c];
        y[r] = s;
    }
}

// Same loop, int8 weights. The scale is constant along a row, so it is applied
// once after the dot product instead of once per element.
static void gemv_i8(const int8_t* Q, const float* scale, const float* x, float* y, int r0, int r1, int C) {
    for (int r = r0; r < r1; ++r) {
        const int8_t* q = Q + (size_t)r * C;
        float a[8] = {0};
        int c = 0;
        for (; c + 8 <= C; c += 8)
            for (int k = 0; k < 8; ++k) a[k] += (float)q[c + k] * x[c + k];
        float s = 0;
        for (int k = 0; k < 8; ++k) s += a[k];
        for (; c < C; ++c) s += (float)q[c] * x[c];
        y[r] = s * scale[r];
    }
}

// Symmetric per-row (per-output-channel) quantization: scale = max|w| / 127.
static void quantize_rows(const float* W, int8_t* Q, float* scale, int R, int C) {
    for (int r = 0; r < R; ++r) {
        const float* w = W + (size_t)r * C;
        float amax = 0;
        for (int c = 0; c < C; ++c) amax = std::max(amax, std::fabs(w[c]));
        float s = amax > 0 ? amax / 127.0f : 1.0f;
        scale[r] = s;
        for (int c = 0; c < C; ++c) {
            int v = (int)std::lrint(w[c] / s);
            Q[(size_t)r * C + c] = (int8_t)std::min(127, std::max(-127, v));
        }
    }
}

// Split rows across T threads. Spawning threads per call costs ~10s of us;
// that is visible on small matrices and is part of what you are measuring.
template <class K>
static void parallel_rows(int R, int T, K kernel) {
    if (T <= 1) { kernel(0, R); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t) {
        int r0 = (int)((long long)R * t / T), r1 = (int)((long long)R * (t + 1) / T);
        th.emplace_back([=] { kernel(r0, r1); });
    }
    for (auto& h : th) h.join();
}

template <class F>
static double best_seconds(F f, int reps) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        auto t0 = clk::now();
        f();
        double s = std::chrono::duration<double>(clk::now() - t0).count();
        best = std::min(best, s);
    }
    return best;
}

int main(int argc, char** argv) {
    int R = argc > 1 ? atoi(argv[1]) : 8192;
    int C = argc > 2 ? atoi(argv[2]) : 8192;
    int reps = argc > 3 ? atoi(argv[3]) : 20;
    int T = argc > 4 ? atoi(argv[4]) : 1;

    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> rowmag(0.005f, 0.05f);
    std::vector<float> W((size_t)R * C), x(C), y32(R), y8(R), scale(R);
    std::vector<int8_t> Q((size_t)R * C);
    for (int r = 0; r < R; ++r) {
        float m = rowmag(rng);  // rows with different magnitudes, like a real layer
        for (int c = 0; c < C; ++c) W[(size_t)r * C + c] = nd(rng) * m;
    }
    for (auto& v : x) v = nd(rng);
    quantize_rows(W.data(), Q.data(), scale.data(), R, C);

    double t32 = best_seconds([&] {
        parallel_rows(R, T, [&](int a, int b) { gemv_f32(W.data(), x.data(), y32.data(), a, b, C); });
    }, reps);
    double t8 = best_seconds([&] {
        parallel_rows(R, T, [&](int a, int b) { gemv_i8(Q.data(), scale.data(), x.data(), y8.data(), a, b, C); });
    }, reps);

    double b32 = (double)R * C * 4 + C * 4 + R * 4;
    double b8 = (double)R * C * 1 + R * 4 + C * 4 + R * 4;
    double err = 0, ref = 0;
    for (int r = 0; r < R; ++r) {
        err += (y8[r] - y32[r]) * (y8[r] - y32[r]);
        ref += y32[r] * y32[r];
    }
    double rel = std::sqrt(err / ref);

    printf("GEMV %d x %d, best of %d, %d thread(s)\n", R, C, reps, T);
    printf("fp32 weights: %7.2f ms  %6.1f MB moved  %6.1f GB/s\n", t32 * 1e3, b32 / 1e6, b32 / t32 / 1e9);
    printf("int8 weights: %7.2f ms  %6.1f MB moved  %6.1f GB/s\n", t8 * 1e3, b8 / 1e6, b8 / t8 / 1e9);
    printf("speedup %.2fx (byte ratio %.2fx), relative output error %.2e\n", t32 / t8, b32 / b8, rel);
    if (rel > 1e-2) {
        printf("FAIL: relative error too large\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
