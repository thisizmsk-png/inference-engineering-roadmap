// cache_walk.c - see the cache hierarchy from user space (MIT).
// Part 1: random pointer chase over growing working sets -> ns per load (latency steps).
// Part 2: fixed 256 MiB array, touch one int every `stride` bytes -> ns per touch.
// Build: cc -O2 -std=c11 cache_walk.c -o cache_walk     Run: ./cache_walk
// clock_gettime and CLOCK_MONOTONIC are POSIX, not ISO C: strict -std=c11 on glibc hides them
// unless this is defined before the first #include.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e9 + t.tv_nsec;
}

static uint64_t rng = 88172645463325252ull;
static uint64_t xorshift(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

int main(void) {
  printf("# part 1: working_set_bytes,ns_per_load\n");
  for (size_t bytes = 4 << 10; bytes <= (256u << 20); bytes *= 2) {
    size_t n = bytes / sizeof(size_t);
    size_t* next = malloc(n * sizeof(size_t));
    size_t* order = malloc(n * sizeof(size_t));
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = n - 1; i > 0; --i) { size_t j = xorshift() % (i + 1); size_t t = order[i]; order[i] = order[j]; order[j] = t; }
    for (size_t i = 0; i < n; ++i) next[order[i]] = order[(i + 1) % n];  // one big random cycle
    size_t p = 0, steps = 20 * 1000 * 1000;
    for (size_t i = 0; i < n; ++i) p = next[p];  // warm up
    double t0 = now_ns();
    for (size_t i = 0; i < steps; ++i) p = next[p];  // each load depends on the previous one
    double t1 = now_ns();
    printf("%zu,%.2f%s\n", bytes, (t1 - t0) / steps, p == (size_t)-1 ? "!" : "");
    free(next); free(order);
  }
  printf("# part 2: stride_bytes,ns_per_touch\n");
  size_t bytes = 256u << 20;
  char* buf = malloc(bytes);
  for (size_t i = 0; i < bytes; ++i) buf[i] = (char)i;
  for (size_t stride = 4; stride <= 4096; stride *= 2) {
    volatile int sink = 0; int sum = 0;
    size_t touches = 0;
    double t0 = now_ns();
    for (size_t i = 0; i < bytes; i += stride) { sum += *(int*)(buf + i); ++touches; }
    double t1 = now_ns();
    sink = sum; (void)sink;
    printf("%zu,%.3f\n", stride, (t1 - t0) / touches);
  }
  free(buf);
  return 0;
}
