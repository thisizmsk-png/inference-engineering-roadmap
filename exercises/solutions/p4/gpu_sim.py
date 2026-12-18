"""Paper-and-pencil GPU models you can run without a GPU (Days 93, 99, 100, 108).

Standard library only.  Run:  python3 gpu_sim.py

1. coalescing: how many 32-byte sectors one warp-wide load touches
2. bank conflicts: how many shared-memory wavefronts one warp-wide access needs
3. occupancy: how many warps fit on an SM given threads, registers and shared memory

These are simplified models of what the CUDA Programming Guide describes (sections
2.3.4.1, 2.3.4.2.2 and 2.3.7). They ignore caches, so they are the worst case for
loads that miss in L1/L2, which is the case that matters for streaming kernels.
"""
import math

WARP = 32
SECTOR = 32          # bytes: the unit of DRAM <-> L2 traffic
BANKS = 32           # shared memory banks, 4 bytes wide


# ---------------------------------------------------------------- coalescing
def sectors(addresses, elem_bytes):
    """Distinct 32-byte sectors touched by one warp's load of elem_bytes each."""
    s = set()
    for a in addresses:
        for b in range(a, a + elem_bytes):
            s.add(b // SECTOR)
    return len(s)


def efficiency(addresses, elem_bytes):
    useful = len(set(addresses)) * elem_bytes
    return useful / (sectors(addresses, elem_bytes) * SECTOR)


def demo_coalescing():
    print("== coalescing: one warp loads 32 floats ==")
    base = 0
    cases = {
        "contiguous x[tid]": [base + 4 * t for t in range(WARP)],
        "offset by 1 x[tid+1]": [base + 4 * (t + 1) for t in range(WARP)],
        "stride 2 x[2*tid]": [base + 8 * t for t in range(WARP)],
        "stride 32 x[32*tid]": [base + 128 * t for t in range(WARP)],
        "column of 1024-wide fp32 matrix": [base + 4 * 1024 * t for t in range(WARP)],
        "same address (1 sector, broadcast)": [base for _ in range(WARP)],
    }
    out = {}
    for name, addrs in cases.items():
        n = sectors(addrs, 4)
        e = efficiency(addrs, 4)
        out[name] = (n, e)
        print("%-34s sectors=%2d  efficiency=%5.1f%%" % (name, n, 100 * e))
    assert out["contiguous x[tid]"] == (4, 1.0)
    assert out["offset by 1 x[tid+1]"][0] == 5
    assert out["stride 2 x[2*tid]"] == (8, 0.5)
    assert out["stride 32 x[32*tid]"][0] == 32
    # wider loads: float4 per thread = 16 B, 512 B per warp, still 100%
    v4 = [16 * t for t in range(WARP)]
    assert sectors(v4, 16) == 16 and efficiency(v4, 16) == 1.0
    print("float4 per thread (16 B): sectors=16 efficiency=100.0%")


# ---------------------------------------------------------------- bank conflicts
def wavefronts(word_addresses):
    """Shared-memory accesses for one warp: the max number of DISTINCT 4-byte words
    that map to the same bank. Threads reading the same word are served by one
    broadcast, so they do not conflict."""
    per_bank = {}
    for w in word_addresses:
        per_bank.setdefault(w % BANKS, set()).add(w)
    return max(len(v) for v in per_bank.values())


def demo_banks():
    print("== shared memory: a 32x32 float tile, one warp = 32 threads with tx = 0..31 ==")
    ty = 0
    for width, label in ((32, "tile[32][32]"), (33, "tile[32][33] (padded)")):
        row = [ty * width + tx for tx in range(WARP)]          # tile[ty][tx]
        col = [tx * width + ty for tx in range(WARP)]          # tile[tx][ty]
        r, c = wavefronts(row), wavefronts(col)
        print("%-22s row read tile[ty][tx]: %2d-way   column read tile[tx][ty]: %2d-way" % (label, r, c))
        if width == 32:
            assert r == 1 and c == 32
        else:
            assert r == 1 and c == 1
    stride2 = [2 * tx for tx in range(WARP)]
    print("stride-2 words s[2*tx]: %d-way" % wavefronts(stride2))
    assert wavefronts(stride2) == 2
    assert wavefronts([7] * WARP) == 1  # broadcast


# ---------------------------------------------------------------- occupancy
# Per-SM limits from the CUDA Programming Guide's compute-capability table.
ARCH = {
    "A100 (sm_80)": dict(max_warps=64, max_blocks=32, regs=65536, smem=164 * 1024),
    "L4 (sm_89)": dict(max_warps=48, max_blocks=24, regs=65536, smem=100 * 1024),
    "H100 (sm_90)": dict(max_warps=64, max_blocks=32, regs=65536, smem=228 * 1024),
}
REG_ALLOC_UNIT = 256      # registers are allocated per warp in units of 256
SMEM_RESERVED = 1024      # bytes reserved per block by the system


def occupancy(arch, threads_per_block, regs_per_thread, smem_per_block):
    a = ARCH[arch]
    warps_per_block = math.ceil(threads_per_block / WARP)
    regs_per_warp = math.ceil(regs_per_thread * WARP / REG_ALLOC_UNIT) * REG_ALLOC_UNIT
    limits = {
        "warps": a["max_warps"] // warps_per_block,
        "blocks": a["max_blocks"],
        "registers": a["regs"] // (regs_per_warp * warps_per_block) if regs_per_thread else 10 ** 9,
        "shared memory": a["smem"] // (smem_per_block + SMEM_RESERVED) if smem_per_block else 10 ** 9,
    }
    blocks = min(limits.values())
    limiter = min(limits, key=limits.get)
    warps = blocks * warps_per_block
    return blocks, warps, warps / a["max_warps"], limiter


def demo_occupancy():
    print("== occupancy ==")
    cases = [
        (256, 32, 0), (256, 64, 0), (256, 128, 0), (256, 255, 0),
        (128, 64, 48 * 1024), (128, 64, 96 * 1024), (1024, 32, 0),
    ]
    for arch in ARCH:
        print(arch)
        for t, r, s in cases:
            b, w, occ, lim = occupancy(arch, t, r, s)
            print("  %4d threads, %3d regs, %3d KiB smem -> %2d blocks, %2d warps, occupancy %5.1f%% (limited by %s)"
                  % (t, r, s // 1024, b, w, 100 * occ, lim))
    assert occupancy("H100 (sm_90)", 256, 32, 0)[2] == 1.0
    assert occupancy("H100 (sm_90)", 256, 128, 0)[1] == 16
    assert occupancy("H100 (sm_90)", 128, 64, 96 * 1024)[0] == 2


if __name__ == "__main__":
    demo_coalescing()
    print()
    demo_banks()
    print()
    demo_occupancy()
    print("all self-tests passed")
