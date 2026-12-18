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

### Critical batch size

The batch size at which a decode step's arithmetic intensity reaches the hardware's ops-to-byte ratio, so the step stops being memory-bound and becomes compute-bound. For bf16 weights it is roughly equal to the ops-to-byte ratio (about 295 on an H100); the KV cache, which each sequence reads separately, pushes it higher.

### Decode

The phase of generation that produces one new token per step after the prompt has been processed. Each step reads every weight and the whole KV cache for a little computation, so it is usually memory-bound.

### False sharing

A slowdown that happens when threads on different cores write to different variables that sit
in the same cache line. The coherence protocol moves the whole line back and forth between
cores even though no data is actually shared.

### FP8

An 8-bit floating-point format. E4M3 (4 exponent bits, 3 mantissa bits, maximum 448) is used for weights and activations; E5M2 (maximum 57,344) trades precision for range. Recent GPUs multiply FP8 natively at twice the bf16 rate. Tensors need a scale to fit the format's narrow range.

### Group quantization

Quantization with one scale (and possibly zero point) per group of consecutive weights, typically 32 to 128, instead of per row or per tensor. Smaller groups confine the damage of large values and cost extra bits for the scales: an fp16 scale per 128 weights adds 0.125 bits per weight.

### KV cache

Stored key and value tensors from earlier tokens, kept per layer, so each new token attends to them without recomputing them. Its size grows with every token and is often what limits how many requests fit in memory.

### Memory bandwidth

The rate at which data can be moved between main memory and the processor, in bytes per
second. It is measured with streaming kernels such as the STREAM triad and is the slope of the
roofline chart.

### Mixture of experts

A model whose MLP layers are replaced by several "expert" MLPs, of which a router picks a few (top-k) for each token. Each token does the FLOPs of the active experts only, but all experts must be stored, and a large batch touches most of them.

### Online softmax

A one-pass softmax that keeps a running maximum and a running sum, rescaling the sum by exp(old max − new max) whenever the maximum grows. Partial results can be merged in any order, which lets attention be computed one block at a time without storing the full score row.

### Ops-to-byte ratio

A processor's peak arithmetic rate divided by its memory bandwidth, in FLOPs per byte (about 295 for an H100 in bf16). A kernel whose arithmetic intensity is below this ratio is memory-bound on that hardware; above it, compute-bound. It is the ridge point of the roofline.

### Outlier features

A small number of activation channels in large transformers whose values are tens of times larger than the rest. With one scale per tensor they force a coarse step size on every other channel, which is why activations are much harder to quantize than weights.

### Perplexity

The exponential of a language model's average negative log-likelihood per token on a text. Lower is better. It is a quick, label-free quality check for quantized models, but only differences measured with the same text, window and stride are comparable.

### Prefill

The phase of generation that processes the whole prompt in one forward pass and fills the KV cache. It does many tokens of matrix-matrix work at once, so it can be compute-bound.

### Quantization

Storing numbers in a format with fewer bits (for example int8, int4 or FP8) by dividing by a scale, rounding, and multiplying back when needed. It shrinks memory and the bytes moved per token and can enable faster arithmetic, at some cost in accuracy.

### Roofline model

A chart and a bound: attainable performance is the minimum of peak compute and memory
bandwidth multiplied by arithmetic intensity. It tells you whether a kernel is compute-bound or
memory-bound and how far it is from the best possible speed.

### SIMD

Single instruction, multiple data: vector instructions that apply one operation to several
values at once, such as 4, 8 or 16 floats per instruction with NEON, AVX2 or AVX-512.

### TPOT

Time per output token: the average time between streamed tokens after the first one, closely related to inter-token latency. It is set mostly by the cost of a decode step.

### TTFT

Time to first token: the time from sending a request to receiving the first generated token. It includes queueing, tokenization and prefill.

### Zero point

The integer code that represents the real value zero in asymmetric quantization, so that a range not centred on zero (such as non-negative activations) can use all the integer levels. Zero must round-trip exactly because zeros are common and meaningful.
