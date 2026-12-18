# Glossary

Short definitions of terms the course uses, in alphabetical order. Days link to an entry the
first time a term appears.

### Arithmetic intensity

The number of floating-point operations a kernel performs per byte it moves to or from main
memory. Low intensity means the kernel is limited by memory bandwidth; high intensity means it
can be limited by compute.

### Cache line

The unit in which data moves between memory and the CPU caches, 64 bytes on most current
CPUs (128 bytes on some). Touching one byte brings in the whole line, so access patterns that
use every byte of each line are faster.

### False sharing

A slowdown that happens when threads on different cores write to different variables that sit
in the same cache line. The coherence protocol moves the whole line back and forth between
cores even though no data is actually shared.

### Memory bandwidth

The rate at which data can be moved between main memory and the processor, in bytes per
second. It is measured with streaming kernels such as the STREAM triad and is the slope of the
roofline chart.

### Roofline model

A chart and a bound: attainable performance is the minimum of peak compute and memory
bandwidth multiplied by arithmetic intensity. It tells you whether a kernel is compute-bound or
memory-bound and how far it is from the best possible speed.

### SIMD

Single instruction, multiple data: vector instructions that apply one operation to several
values at once, such as 4, 8 or 16 floats per instruction with NEON, AVX2 or AVX-512.
