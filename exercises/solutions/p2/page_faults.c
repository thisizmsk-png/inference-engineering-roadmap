// page_faults.c - count minor page faults when a large allocation is first touched (MIT).
// Build: cc -O2 -std=c11 page_faults.c -o page_faults     Run: ./page_faults 512
// clock_gettime and CLOCK_MONOTONIC are POSIX, not ISO C: strict -std=c11 on glibc hides them
// unless this is defined before the first #include.
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE  // macOS hides rusage.ru_minflt under strict POSIX; glibc ignores this
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

// Touch one byte per page and return a checksum, so the compiler cannot drop the writes
// (a memset into memory that is never read can be removed as a dead store; see Day 1).
static unsigned long touch(volatile char* p, size_t bytes, long page, char v) {
  unsigned long s = 0;
  for (size_t i = 0; i < bytes; i += (size_t)page) { p[i] = v; s += (unsigned char)p[i]; }
  return s;
}

static long minflt(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_minflt; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

int main(int argc, char** argv) {
  size_t mib = argc > 1 ? (size_t)atol(argv[1]) : 512, bytes = mib << 20;
  long page = sysconf(_SC_PAGESIZE);
  long f0 = minflt();
  char* p = malloc(bytes);                  // reserves virtual address space; usually no faults yet
  long f1 = minflt();
  double t0 = now_ms();
  unsigned long s1 = touch(p, bytes, page, 1);   // first touch: one fault per page
  double t1 = now_ms();
  long f2 = minflt();
  unsigned long s2 = touch(p, bytes, page, 2);   // second touch: pages are already mapped
  double t2 = now_ms();
  long f3 = minflt();
  printf("page size %ld bytes, %zu MiB = %zu pages\n", page, mib, bytes / page);
  printf("malloc:       %ld faults\n", f1 - f0);
  printf("first touch:  %ld faults, %.1f ms\n", f2 - f1, t1 - t0);
  printf("second touch: %ld faults, %.1f ms\n", f3 - f2, t2 - t1);
  printf("(checksums %lu %lu)\n", s1, s2);
  free(p);
  return 0;
}
