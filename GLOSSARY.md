# Glossary

Short definitions of terms the course uses, in alphabetical order. Days link to an entry the
first time a term appears.

### Acceptance rate

In speculative decoding, the probability that the target model accepts a drafted token, written α. With k drafted tokens per step and a constant α, the expected number of tokens produced per target forward pass is (1 − α^(k+1)) / (1 − α).

### All-reduce

A collective operation that leaves every worker with the element-wise reduction (usually the sum) of all workers' buffers. The ring algorithm runs it as a reduce-scatter followed by an all-gather and sends about twice the buffer size per worker, whatever the number of workers.

### Architecture decision record

A short document (ADR) that records one design decision: its context, the decision, its status and its consequences. A numbered series of ADRs lets later engineers see why the system is the way it is before changing it.

### Arithmetic intensity

The number of floating-point operations a kernel performs per byte it moves to or from main
memory. Low intensity means the kernel is limited by memory bandwidth; high intensity means it
can be limited by compute.

### Backpressure

Pushing back on senders when a system is at capacity, for example by bounding a queue and rejecting excess requests with HTTP 429, instead of accepting unbounded work. It keeps accepted requests within their latency targets during overload.

### Bank conflict

A slowdown in GPU shared memory when threads of one warp access different 4-byte words that map to the same one of its 32 banks; the accesses are serialized. Padding a tile's row by one element is the classic fix.

### Blameless postmortem

A written review of an incident that looks for the system and process causes that allowed it, not a person to blame. It records impact, timeline, root cause and specific action items, so the same failure does not recur.

### Cache line

The unit in which data moves between memory and the CPU caches, 64 bytes on most current
CPUs (128 bytes on some). Touching one byte brings in the whole line, so access patterns that
use every byte of each line are faster.

### Chunked prefill

Splitting a long prompt's prefill into chunks processed over several scheduler iterations, with a fixed prefill-token budget per iteration, so one long prompt cannot stall every other request's decode step.

### Constrained decoding

Generation that only allows tokens keeping the output valid under a grammar or JSON schema: at each step a mask removes every token that would break the grammar before sampling. Engines precompile the grammar so the mask costs little per step; output becomes reliably parseable, but a too-tight grammar can lower answer quality.

### Context parallelism

Splitting one long sequence across several devices along the token dimension, so each holds part of the KV cache and computes attention for its share. Ring attention passes key and value blocks around the devices while they compute, which lets context grow with the number of devices.

### Continuous batching

Iteration-level scheduling: at every decode step the engine adds waiting requests to free batch slots and removes finished ones, instead of running a fixed batch until all its requests finish. It keeps the GPU busy when output lengths vary.

### Critical batch size

The batch size at which a decode step's arithmetic intensity reaches the hardware's ops-to-byte ratio, so the step stops being memory-bound and becomes compute-bound. For bf16 weights it is roughly equal to the ops-to-byte ratio (about 295 on an H100); the KV cache, which each sequence reads separately, pushes it higher.

### CUDA graph

A recorded sequence of GPU operations (kernels, copies) that can be replayed with a single launch. It removes per-kernel CPU launch overhead, which dominates small-batch decode, but requires fixed shapes and memory addresses.

### Decode

The phase of generation that produces one new token per step after the prompt has been processed. Each step reads every weight and the whole KV cache for a little computation, so it is usually memory-bound.

### Disaggregation

Running the prefill and decode phases of LLM inference on separate pools of workers, and moving the KV cache from prefill to decode workers. Each pool can then be sized and tuned for its own bottleneck: compute for prefill, memory bandwidth and latency for decode.

### False sharing

A slowdown that happens when threads on different cores write to different variables that sit
in the same cache line. The coherence protocol moves the whole line back and forth between
cores even though no data is actually shared.

### FlashAttention

An exact attention algorithm that processes queries, keys and values in tiles held in on-chip memory and uses the [online softmax](#online-softmax), so the full score matrix is never written to main memory. It turns attention's memory traffic from quadratic in sequence length to linear; later versions improve parallelism and use newer GPU features.

### FP4

4-bit floating point (E2M1: one sign, two exponent bits and one mantissa bit), usable only with shared scales. MXFP4 (an Open Compute Project format) gives each block of 32 values a power-of-two E8M0 scale, about 4.25 bits per value; NVIDIA's NVFP4 gives each block of 16 values an FP8 E4M3 scale plus one FP32 scale per tensor, about 4.5 bits per value, and is natively supported by Blackwell GPUs.

### FP8

An 8-bit floating-point format. E4M3 (4 exponent bits, 3 mantissa bits, maximum 448) is used for weights and activations; E5M2 (maximum 57,344) trades precision for range. Recent GPUs multiply FP8 natively at twice the bf16 rate. Tensors need a scale to fit the format's narrow range.

### Goodput

The rate of requests (or tokens) that met their latency objectives, such as TTFT and TPOT targets. Unlike throughput, it does not count work delivered too late to be useful.

### Group quantization

Quantization with one scale (and possibly zero point) per group of consecutive weights, typically 32 to 128, instead of per row or per tensor. Smaller groups confine the damage of large values and cost extra bits for the scales: an fp16 scale per 128 weights adds 0.125 bits per weight.

### Grouped-query attention

Attention in which several query heads share one key head and one value head (GQA). It shrinks the KV cache by the ratio of query heads to KV heads, for example 4× in Llama 3 8B (32 to 8). Multi-query attention (MQA) is the extreme case with a single KV head.

### Kernel fusion

Combining several operations into one GPU kernel so intermediate results stay in registers or shared memory instead of being written to and read back from main memory. It mainly speeds up memory-bound chains such as residual add plus normalization.

### KV cache

Stored key and value tensors from earlier tokens, kept per layer, so each new token attends to them without recomputing them. Its size grows with every token and is often what limits how many requests fit in memory.

### Little's law

In a stable system, the average number of items inside equals the arrival rate times the average time each spends inside (L = λW). It holds regardless of distributions and is a quick consistency check for load-test results.

### LoRA

Low-rank adaptation: fine-tuning that freezes the base weights and learns, for a chosen matrix W, two small matrices A (r × d_in) and B (d_out × r) whose product is added to W, with rank r of about 8–64. An adapter adds r × (d_in + d_out) parameters per adapted matrix, so one server can keep many adapters next to one base model and batch requests for different adapters together.

### Memory bandwidth

The rate at which data can be moved between main memory and the processor, in bytes per
second. It is measured with streaming kernels such as the STREAM triad and is the slope of the
roofline chart.

### Memory coalescing

Combining the memory accesses of a warp's 32 threads into as few 32-byte sectors as possible. When neighbouring threads access neighbouring addresses, every byte moved is used; strided or scattered access moves many unused bytes.

### Mixture of experts

A model whose MLP layers are replaced by several "expert" MLPs, of which a router picks a few (top-k) for each token. Each token does the FLOPs of the active experts only, but all experts must be stored, and a large batch touches most of them.

### Multi-head latent attention

DeepSeek's attention variant (MLA) that caches one compressed latent vector per token and layer, plus a small rotary-position part, instead of full per-head keys and values; the heads' keys and values are reconstructed from the latent. DeepSeek-V3 caches 512 + 64 = 576 values per layer per token, about 68.6 KiB per token in bf16 over its 61 layers.

### Occupancy

The number of warps resident on a GPU streaming multiprocessor divided by the maximum it supports. It is limited by threads per block, registers per thread and shared memory per block. Higher occupancy helps hide latency but is not a goal in itself.

### Online softmax

A one-pass softmax that keeps a running maximum and a running sum, rescaling the sum by exp(old max − new max) whenever the maximum grows. Partial results can be merged in any order, which lets attention be computed one block at a time without storing the full score row.

### Ops-to-byte ratio

A processor's peak arithmetic rate divided by its memory bandwidth, in FLOPs per byte (about 295 for an H100 in bf16). A kernel whose arithmetic intensity is below this ratio is memory-bound on that hardware; above it, compute-bound. It is the ridge point of the roofline.

### Outlier features

A small number of activation channels in large transformers whose values are tens of times larger than the rest. With one scale per tensor they force a coarse step size on every other channel, which is why activations are much harder to quantize than weights.

### Paged attention

Storing the KV cache in fixed-size blocks drawn from a shared pool, with a per-sequence block table mapping token positions to blocks, and attention kernels that read through that table. It removes most KV memory waste and enables sharing and preemption.

### Perplexity

The exponential of a language model's average negative log-likelihood per token on a text. Lower is better. It is a quick, label-free quality check for quantized models, but only differences measured with the same text, window and stride are comparable.

### Prefill

The phase of generation that processes the whole prompt in one forward pass and fills the KV cache. It does many tokens of matrix-matrix work at once, so it can be compute-bound.

### Prefix caching

Reusing the KV cache of a prompt prefix that an earlier request already computed, typically by hashing full KV blocks together with all tokens before them. It skips prefill work for shared system prompts and conversation history.

### Quantization

Storing numbers in a format with fewer bits (for example int8, int4 or FP8) by dividing by a scale, rounding, and multiplying back when needed. It shrinks memory and the bytes moved per token and can enable faster arithmetic, at some cost in accuracy.

### Roofline model

A chart and a bound: attainable performance is the minimum of peak compute and memory
bandwidth multiplied by arithmetic intensity. It tells you whether a kernel is compute-bound or
memory-bound and how far it is from the best possible speed.

### RoPE

Rotary position embedding: positions are encoded by rotating pairs of query and key dimensions by an angle proportional to the token's position, so the score between two tokens depends on their distance. Context-extension methods rescale those rotation frequencies to reach longer contexts than the model was trained on.

### SIMD

Single instruction, multiple data: vector instructions that apply one operation to several
values at once, such as 4, 8 or 16 floats per instruction with NEON, AVX2 or AVX-512.

### SLO

Service-level objective: a target for a measured service behaviour over a time window, for example 99% of requests have a time to first token under one second over 30 days. The allowed shortfall is the error budget.

### Speculative decoding

A way to produce several tokens per forward pass of a large model: a cheap draft model (or another drafter) proposes k tokens and the target model checks them all in one pass. A rejection-sampling rule keeps the output distribution exactly the same as the target's.

### Streaming multiprocessor

The GPU's basic processing unit (SM): it holds registers, shared memory and schedulers, and runs many warps from one or more thread blocks at once. An H100 SXM has 132 SMs.

### Tensor core

A GPU unit that performs small matrix multiply-accumulates in one instruction, for low-precision inputs (fp16, bf16, FP8, int8) with higher-precision accumulation. Dense matmul peak throughput figures refer to tensor cores.

### Tensor parallelism

Splitting each weight matrix of a layer across several devices so they compute one layer together. In the Megatron scheme the first MLP matrix is split by columns and the second by rows, so each transformer layer needs two all-reduces per forward pass.

### TPOT

Time per output token: the average time between streamed tokens after the first one, closely related to inter-token latency. It is set mostly by the cost of a decode step.

### TTFT

Time to first token: the time from sending a request to receiving the first generated token. It includes queueing, tokenization and prefill.

### Warp

A group of 32 GPU threads that the hardware schedules and issues together. Threads in a warp that take different branches run the paths one after the other (divergence); memory accesses are combined per warp.

### Zero point

The integer code that represents the real value zero in asymmetric quantization, so that a range not centred on zero (such as non-negative activations) can use all the integer levels. Zero must round-trip exactly because zeros are common and meaningful.
