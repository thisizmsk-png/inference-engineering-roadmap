// peak.c - measure single-core vector FMA throughput (MIT).
// Uses the GCC/Clang vector extension so the compiler cannot fall back to scalar code
// (a plain float loop often compiles to scalar FMAs: check with -S, as Day 11 shows).
// Build: cc -O3 -march=native -std=gnu11 peak.c -o peak   (Apple silicon: -mcpu=native)
// Compare with: lanes per vector x 2 FLOP per FMA x FMA units per core x GHz.
#include <stdio.h>
#include <time.h>

#if defined(__AVX512F__)
#define VBYTES 64
#elif defined(__AVX__)
#define VBYTES 32
#else
#define VBYTES 16   /* SSE or NEON */
#endif
typedef float vf __attribute__((vector_size(VBYTES)));
#define LANES (VBYTES / 4)
#define ACC 16      /* independent vector chains: >= FMA latency x FMA units on common cores */

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
  volatile float m_in = 0.9999999f, a_in = 1e-7f;
  vf m, a, acc[ACC];
  for (int l = 0; l < LANES; ++l) { m[l] = m_in; a[l] = a_in; }
  for (int k = 0; k < ACC; ++k) for (int l = 0; l < LANES; ++l) acc[k][l] = (float)(k + l);
  const long iters = 100 * 1000 * 1000;
  double t0 = now_s();
  for (long i = 0; i < iters; ++i)
    for (int k = 0; k < ACC; ++k) acc[k] = acc[k] * m + a;
  double t1 = now_s();
  float s = 0;
  for (int k = 0; k < ACC; ++k) for (int l = 0; l < LANES; ++l) s += acc[k][l];
  double flops = 2.0 * ACC * LANES * iters;
  printf("vector width %d floats: %.1f GFLOP/s on one core (checksum %g)\n", LANES, flops / (t1 - t0) / 1e9, s);
  return 0;
}
