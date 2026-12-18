# Optional track · AWS Neuron and NKI kernels

Six sessions of about 90 minutes for learners who want to write kernels for AWS Trainium or
Inferentia with the Neuron Kernel Interface (NKI), a Python-embedded kernel language. It can
replace the Option A or B capstone (P6 Option C) or follow the course. It assumes Phase 4 (the
GPU memory hierarchy, tiling, the tiled matmul and fused softmax), because the ideas carry over
almost one to one; the vocabulary does not.

**What you need.** NKI installed as described in the
[Neuron SDK's NKI setup guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/setup-env.html)
(accessed 2026-12-18). Sessions 1–5 run on the
[NKI CPU simulator](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/nki_simulator.html)
(accessed 2026-12-18), which checks a kernel's outputs on ordinary NumPy arrays. The simulator does
not predict performance, so session 6's timings need a Trainium or Inferentia instance. Without
one, do session 6 as a written performance model and say so in your write-up.

The NKI documentation changes quickly between Neuron SDK releases. If a link below has moved,
start from the [NKI documentation home](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)
(accessed 2026-12-18) and note the release you used in your results.

## Session 1 · The machine model

**Outcome.** You can draw a NeuronCore's memory hierarchy (HBM, the on-chip SBUF and PSUM buffers)
and its compute engines, and map each to the GPU concept it resembles. Artifact:
`nki/notes/machine-model.md` with the diagram and a GPU-to-Neuron mapping table.

1. (25 min) Read "Memory hierarchy" in
   [The Trainium Memory Hierarchy](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/about/memory-hierarchy-overview.html#memory-hierarchy),
   both external and internal memory.
2. (25 min) Read the Tensor, Vector, Scalar and GpSimd engine sections of the
   [Trainium2 architecture guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html);
   skip the data-movement updates.
3. (30 min) Write the mapping table: SBUF against shared memory, PSUM against registers and
   accumulators, the Tensor Engine against tensor cores, DMA against asynchronous copies. For each
   row, write one difference that matters for kernel design.
4. (10 min) Self-check: why must data move from HBM into SBUF before the Tensor Engine can use it,
   and what plays that role on a GPU?

## Session 2 · First kernel in the simulator

**Outcome.** A tensor-add kernel runs in the CPU simulator and matches NumPy. Artifact:
`nki/add.py` with a test.

1. (30 min) Work through Steps 1–8 of the
   [NKI quickstart](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/quickstart-implement-run-kernel.html),
   adapting Step 8 to call your kernel through the simulator instead of a device.
2. (20 min) Read "Quick Start" and "Running the Simulator" in the
   [NKI CPU simulator guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/nki_simulator.html#quick-start).
3. (30 min) Write `add.py` and a test that compares the simulator's output with `a + b` for three
   shapes, including one whose partition dimension is less than 128.
4. (10 min) Self-check: what does the simulator verify, and what can it not tell you?

## Session 3 · Tiling and layout

**Outcome.** You can explain the partition and free dimensions of an NKI tile and write a kernel
that processes an input larger than one tile. Artifact: `nki/softmax.py`, a row-wise softmax over
inputs with more than 128 rows, tested in the simulator.

1. (25 min) Read [What is Tiling?](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/about/tiling-overview.html)
   (the whole page), then "Tensor Values" through "View primitives" in the
   [NKI language guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/nki-language-guide.html#anatomy-of-a-tensor).
2. (45 min) Write the softmax kernel: loop over 128-row tiles, compute the row max, the exponentials
   and the row sum on chip, and store the result. Compare with your Day 102 Triton or NumPy softmax.
3. (10 min) Test shapes that are and are not multiples of 128.
4. (10 min) Self-check: why is the partition dimension limited to 128, and how does that shape the
   loop structure compared with a CUDA thread block?

## Session 4 · Matrix multiplication

**Outcome.** A tiled matmul kernel is correct in the simulator for shapes that span several tiles in
M, N and K. Artifact: `nki/matmul.py` with tests.

1. (25 min) Read [the NKI matrix multiplication tutorial](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/tutorials/matrix_multiplication.html)
   from "Basic compute kernel" through "Tiling matrix multiplications".
2. (45 min) Write the tiled matmul: accumulate partial products over K in PSUM, copy each finished
   output tile to SBUF and store it. Test against `numpy.matmul` at three sizes.
3. (10 min) Count HBM reads of A and B for your loop order, as you did for the GPU matmul on Day 107.
4. (10 min) Self-check: why does accumulating in PSUM matter, and what would happen to traffic if
   each partial product went back to HBM?

## Session 5 · Optimizing data movement

**Outcome.** Your matmul applies at least one of the tutorial's optimizations and a written model
predicts the reduction in HBM traffic. Artifact: `nki/matmul_opt.py` and `nki/notes/traffic.md`.

1. (25 min) Read "Optimization 1" through "Optimization 3" of the
   [matrix multiplication tutorial](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/tutorials/matrix_multiplication.html#optimization-1-removing-redundant-loads),
   then "Improving Arithmetic Intensity" in the
   [NKI performance guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki_perf_guide.html#improving-arithmetic-intensity).
2. (40 min) Apply blocking in M and N (Optimization 2) and keep the session 4 tests passing.
3. (15 min) Write the traffic model: bytes loaded from HBM before and after, and the arithmetic
   intensity of each version.
4. (10 min) Self-check: which GPU optimization from Phase 4 is this the same idea as?

## Session 6 · Measure and write up

**Outcome.** Measured or modelled performance of your kernels with an honest statement of which it
is. Artifact: `nki/RESULTS.md`, and for P6 Option C the capstone write-up.

1. (20 min) Read "Testing Correctness and Benchmarking" in the
   [matrix multiplication tutorial](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/tutorials/matrix_multiplication.html#testing-correctness-and-benchmarking).
2. (40 min) With hardware: benchmark the session 4 and session 5 kernels as the tutorial shows and
   compare achieved throughput with the device's peak. Without hardware: estimate each kernel's time
   from your traffic model and the published bandwidth and compute figures, and label it an estimate.
3. (20 min) Write `RESULTS.md`: correctness evidence, the numbers, the gap to peak and its likely
   cause.
4. (10 min) Self-check: why can a simulator-only result support correctness claims but not
   performance claims?

## Sources

- [AWS Neuron documentation: Neuron Kernel Interface (NKI)](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html), accessed 2026-12-18
- [AWS Neuron documentation: How to set up your environment for NKI development](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/setup-env.html), accessed 2026-12-18
- [AWS Neuron documentation: NKI CPU Simulator](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/nki_simulator.html), accessed 2026-12-18
- [AWS Neuron documentation: The Trainium Memory Hierarchy](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/about/memory-hierarchy-overview.html), accessed 2026-12-18
- [AWS Neuron documentation: Trainium2 Architecture Guide for NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html), accessed 2026-12-18
- [AWS Neuron documentation: Quickstart: Implement and run your first kernel](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/quickstart-implement-run-kernel.html), accessed 2026-12-18
- [AWS Neuron documentation: What is Tiling?](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/about/tiling-overview.html), accessed 2026-12-18
- [AWS Neuron documentation: NKI Language Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/nki-language-guide.html), accessed 2026-12-18
- [AWS Neuron documentation: NKI tutorial, Matrix multiplication](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/tutorials/matrix_multiplication.html), accessed 2026-12-18
- [AWS Neuron documentation: NKI Performance Optimizations](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki_perf_guide.html), accessed 2026-12-18
