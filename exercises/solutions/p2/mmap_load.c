// mmap_load.c - read(2) a weights file into a buffer vs mmap(2) it and touch every page (MIT).
// Build: cc -O2 -std=c11 mmap_load.c -o mmap_load
// Make a test file first:  dd if=/dev/urandom of=weights.bin bs=1m count=512   (Linux: bs=1M)
// Run:   ./mmap_load weights.bin
// clock_gettime and CLOCK_MONOTONIC are POSIX, not ISO C: strict -std=c11 on glibc hides them
// unless this is defined before the first #include.
#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static unsigned long touch(const unsigned char* p, size_t n, long page) {
  unsigned long s = 0;
  for (size_t i = 0; i < n; i += (size_t)page) s += p[i];  // one byte per page forces the page in
  return s;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s file\n", argv[0]); return 1; }
  long page = sysconf(_SC_PAGESIZE);
  int fd = open(argv[1], O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  struct stat st; fstat(fd, &st);
  size_t n = (size_t)st.st_size;

  double t0 = now_ms();
  unsigned char* buf = malloc(n);
  size_t got = 0;
  while (got < n) { ssize_t r = pread(fd, buf + got, n - got, (off_t)got); if (r <= 0) { perror("read"); return 1; } got += (size_t)r; }
  unsigned long s1 = touch(buf, n, page);
  double t1 = now_ms();

  double t2 = now_ms();
  unsigned char* m = mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0);
  if (m == MAP_FAILED) { perror("mmap"); return 1; }
  double t3 = now_ms();
  unsigned long s2 = touch(m, n, page);
  double t4 = now_ms();

  printf("file %.0f MiB\n", n / 1048576.0);
  printf("read + copy into buffer: %.1f ms\n", t1 - t0);
  printf("mmap call:               %.3f ms (no data read yet)\n", t3 - t2);
  printf("mmap + touch all pages:  %.1f ms\n", t4 - t2);
  printf("checksums equal: %s\n", s1 == s2 ? "yes" : "no");
  munmap(m, n); free(buf); close(fd);
  return 0;
}
