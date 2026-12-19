// ilp.c - instruction-level parallelism: one dependent chain vs several independent chains (MIT).
// Build: cc -O2 -std=c11 ilp.c -o ilp     (do NOT use -ffast-math: it would let the compiler reassociate)
// clock_gettime and CLOCK_MONOTONIC are POSIX, not ISO C: strict -std=c11 on glibc hides them
// unless this is defined before the first #include.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>

static double now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }

int main(void) {
  const long N = 200 * 1000 * 1000;
  volatile float m_in = 0.999999f, a_in = 1e-7f;
  float m = m_in, a = a_in;
  // 1 chain: every multiply-add waits for the previous one -> bounded by FMA latency
  float x = 1.f;
  double t0 = now_ns();
  for (long i = 0; i < N; ++i) x = x * m + a;
  double t1 = now_ns();
  // 4 independent chains: the core can overlap them -> closer to FMA throughput
  float x0 = 1.f, x1 = 1.f, x2 = 1.f, x3 = 1.f;
  double t2 = now_ns();
  for (long i = 0; i < N; i += 4) { x0 = x0 * m + a; x1 = x1 * m + a; x2 = x2 * m + a; x3 = x3 * m + a; }
  double t3 = now_ns();
  printf("1 chain : %.3f ns per op (x=%g)\n", (t1 - t0) / N, x);
  printf("4 chains: %.3f ns per op (sum=%g)\n", (t3 - t2) / N, x0 + x1 + x2 + x3);
  printf("speedup : %.2fx\n", (t1 - t0) / (t3 - t2));
  return 0;
}
