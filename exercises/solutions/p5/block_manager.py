"""A paged KV-cache block manager with prefix caching (Days 137, 139, 141). Stdlib only.

Run:  python3 block_manager.py      # self-tests

Model: GPU memory for the KV cache is a pool of `num_blocks` blocks, each holding
`block_size` tokens for every layer. A sequence owns a list of block ids (its block table).

- allocate/append: a new block is taken only when the last one is full.
- free: blocks are reference-counted; a block returns to the pool when no sequence uses it.
- prefix caching: a FULL block is identified by a hash of all tokens up to and including
  it (hash of the parent block's hash + this block's tokens). A new sequence whose prompt
  starts with the same blocks reuses them instead of recomputing their KV.
- cached-but-unused blocks stay in an LRU list and are evicted only when memory runs out.
- preemption: if a running sequence needs a block and none is free, the scheduler frees a
  victim's blocks and re-queues it (recompute later).
"""
from collections import OrderedDict


class OutOfBlocks(Exception):
    pass


class BlockManager:
    def __init__(self, num_blocks, block_size, enable_prefix_cache=True):
        self.bs = block_size
        self.free = list(range(num_blocks - 1, -1, -1))   # stack of never-used / evicted ids
        self.ref = [0] * num_blocks
        self.block_hash = [None] * num_blocks
        self.cached = {}                                  # hash -> block id (full blocks only)
        self.evictable = OrderedDict()                    # block id -> None, LRU order, ref == 0
        self.tables = {}                                  # seq id -> [block ids]
        self.tokens = {}                                  # seq id -> token list
        self.prefix = enable_prefix_cache
        self.hits = self.lookups = 0

    # ---------------------------------------------------------------- capacity
    def num_free(self):
        return len(self.free) + len(self.evictable)

    def _take_block(self):
        if self.free:
            return self.free.pop()
        if self.evictable:                                # evict least recently used cached block
            b, _ = self.evictable.popitem(last=False)
            h = self.block_hash[b]
            if self.cached.get(h) == b:                   # another block may now own this hash
                del self.cached[h]
            self.block_hash[b] = None
            return b
        raise OutOfBlocks()

    def _release(self, b):
        self.ref[b] -= 1
        assert self.ref[b] >= 0
        if self.ref[b] == 0:
            if self.block_hash[b] is not None:
                self.evictable[b] = None                  # keep contents for future hits
            else:
                self.free.append(b)

    # ---------------------------------------------------------------- sequences
    @staticmethod
    def _chain_hash(parent, toks):
        return hash((parent, tuple(toks)))

    def add_sequence(self, sid, prompt):
        """Allocate blocks for a prompt. Returns the number of prompt tokens whose KV was
        found in the prefix cache (prefill can skip them)."""
        assert sid not in self.tables
        table, parent, reused = [], None, 0
        n_full = len(prompt) // self.bs
        try:
            for i in range(n_full):
                toks = prompt[i * self.bs:(i + 1) * self.bs]
                h = self._chain_hash(parent, toks)
                parent = h
                self.lookups += 1
                b = self.cached.get(h) if self.prefix else None
                if b is not None and reused == i * self.bs:   # only a contiguous prefix counts
                    self.hits += 1
                    if self.ref[b] == 0:
                        self.evictable.pop(b, None)
                    self.ref[b] += 1
                    reused += self.bs
                else:
                    b = self._take_block()
                    self.ref[b] = 1
                    if self.prefix:
                        self.block_hash[b] = h
                        self.cached[h] = b
                table.append(b)
            if len(prompt) % self.bs:
                b = self._take_block()
                self.ref[b] = 1
                table.append(b)
        except OutOfBlocks:
            for b in table:
                self._release(b)
            raise
        self.tables[sid] = table
        self.tokens[sid] = list(prompt)
        return reused

    def append_token(self, sid, tok):
        """Called after each decode step. May raise OutOfBlocks (caller preempts)."""
        toks, table = self.tokens[sid], self.tables[sid]
        if len(toks) % self.bs == 0:
            b = self._take_block()
            self.ref[b] = 1
            table.append(b)
        toks.append(tok)
        if self.prefix and len(toks) % self.bs == 0:      # block just became full: make it shareable
            i = len(toks) // self.bs - 1
            parent = self.block_hash[table[i - 1]] if i > 0 else None
            if i == 0 or parent is not None:
                h = self._chain_hash(parent, toks[i * self.bs:])
                b = table[i]
                if h not in self.cached:
                    self.block_hash[b] = h
                    self.cached[h] = b

    def free_sequence(self, sid):
        for b in reversed(self.tables.pop(sid)):          # release tail first: keeps prefix blocks warm
            self._release(b)
        del self.tokens[sid]

    def table(self, sid):
        return list(self.tables[sid])


# ---------------------------------------------------------------- self-tests
def _test():
    bs = 4
    m = BlockManager(num_blocks=10, block_size=bs)
    # 1. allocation rounds up; append allocates only at block boundaries
    assert m.add_sequence("a", list(range(6))) == 0
    assert len(m.table("a")) == 2 and m.num_free() == 8
    m.append_token("a", 6); m.append_token("a", 7)
    assert len(m.table("a")) == 2
    m.append_token("a", 8)
    assert len(m.table("a")) == 3

    # 2. prefix caching: same first 8 tokens -> 2 blocks shared, refcount 2
    reused = m.add_sequence("b", list(range(8)) + [99, 98])
    assert reused == 8, reused
    assert m.table("b")[:2] == m.table("a")[:2]
    assert m.ref[m.table("a")[0]] == 2

    # 3. a different first block means no reuse at all, even if later tokens match
    assert m.add_sequence("c", [42] + list(range(1, 8))) == 0

    # 4. freeing keeps full blocks cached (evictable) and they are hit again later
    m.free_sequence("a"); m.free_sequence("b"); m.free_sequence("c")
    assert m.num_free() == 10
    assert m.add_sequence("d", list(range(8))) == 8
    m.free_sequence("d")

    # 5. under memory pressure cached blocks are evicted LRU and correctness holds
    m2 = BlockManager(num_blocks=4, block_size=bs)
    m2.add_sequence("x", list(range(8)))
    m2.free_sequence("x")                                 # 2 cached blocks, evictable
    m2.add_sequence("y", list(range(100, 116)))           # needs all 4 -> evicts both
    assert m2.num_free() == 0
    try:
        m2.add_sequence("z", [1])
        raise AssertionError("expected OutOfBlocks")
    except OutOfBlocks:
        pass
    assert "z" not in m2.tables and m2.num_free() == 0   # failed add leaked nothing

    # 6. preemption: free a victim to make room, then the blocked sequence proceeds
    m3 = BlockManager(num_blocks=3, block_size=bs, enable_prefix_cache=False)
    m3.add_sequence("p", list(range(4)))
    m3.add_sequence("q", list(range(8)))
    try:
        m3.append_token("p", 4)
        raise AssertionError("expected OutOfBlocks")
    except OutOfBlocks:
        m3.free_sequence("q")                             # scheduler preempts q (recompute later)
        m3.append_token("p", 4)
    assert len(m3.table("p")) == 2

    # 7. a middle prefix block evicted while a later one stays cached: no stale cache entries
    m4 = BlockManager(num_blocks=4, block_size=bs)
    m4.add_sequence("s", list(range(12)))                 # blocks for hashes h0, h1, h2
    m4.free_sequence("s")                                 # all three evictable (tail released first)
    m4.add_sequence("t", [7] * 8)                         # takes the free block, then evicts LRU (h2)
    m4.free_sequence("t")
    assert m4.add_sequence("u", list(range(12))) == 8     # h0, h1 hit; h2 recomputed
    m4.free_sequence("u")
    for h, b in m4.cached.items():
        assert m4.block_hash[b] == h

    # 8. a shared prompt across many requests: memory use with and without prefix caching
    system = list(range(64))                              # 4 blocks of shared system prompt
    for prefix in (False, True):
        mm = BlockManager(num_blocks=1000, block_size=16, enable_prefix_cache=prefix)
        for r in range(20):
            mm.add_sequence(r, system + [1000 + r] * 20)
        used = 1000 - mm.num_free()
        print("20 requests sharing a 64-token prefix, prefix cache %-5s: %3d blocks in use"
              % (prefix, used))
    print("all self-tests passed")


if __name__ == "__main__":
    _test()
