"""A paged KV-cache block manager with prefix caching (Days 137, 139, 141). Stdlib only.

Run:  python3 block_manager.py      # self-tests

Model: GPU memory for the KV cache is a pool of `num_blocks` blocks, each holding
`block_size` token positions for every layer. A sequence owns a list of block ids (its block
table). The "KV" stored here is simply the token at each position, so a reader can check that
what comes back through the block table is what was written (a mock that can expose bad KV).

- allocate/append: a new block is taken only when the last one is full. Allocation RESERVES
  positions; it does not mean their KV exists yet.
- compute: `computed(sid, n)` records that positions [0, n) now hold KV (the engine calls it
  after the iteration that produced them). Only then are full blocks PUBLISHED to the prefix
  cache, so another request can never reuse a block whose KV is still missing.
- free: blocks are reference-counted. When no sequence uses a block it goes back to the pool,
  or, if it was published, to an LRU list of evictable cached blocks. Unpublished blocks (for
  example a request cancelled mid-prefill) are never cached.
- prefix caching: a full block is identified by a chain hash (parent block's hash + this
  block's tokens). A new sequence whose prompt starts with published blocks reuses them.
- preemption: if a running sequence needs a block and none is free, the scheduler frees a
  victim's blocks and re-queues it (recompute later).
"""
import hashlib

from collections import OrderedDict


class OutOfBlocks(Exception):
    pass


class KVError(Exception):
    """A read found a position whose KV was never computed (a scheduler or cache bug)."""


class BlockManager:
    def __init__(self, num_blocks, block_size, enable_prefix_cache=True):
        self.bs = block_size
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks - 1, -1, -1))   # stack of never-used / evicted ids
        self.ref = [0] * num_blocks
        self.block_hash = [None] * num_blocks              # set only for PUBLISHED blocks
        self.kv = [[None] * block_size for _ in range(num_blocks)]
        self.cached = {}                                  # hash -> block id (published only)
        self.evictable = OrderedDict()                    # block id -> None, LRU order, ref == 0
        self.tables = {}                                  # seq id -> [block ids]
        self.tokens = {}                                  # seq id -> token list
        self.hashes = {}                                  # seq id -> chain hash per full block
        self.roots = {}                                   # seq id -> hash-chain root (namespace)
        self.done = {}                                    # seq id -> positions with KV computed
        self.prefix = enable_prefix_cache
        self.hits = self.lookups = 0

    # ---------------------------------------------------------------- capacity
    def num_free(self):
        return len(self.free) + len(self.evictable)

    def blocks_for(self, n_tokens):
        return -(-n_tokens // self.bs)

    def _take_block(self):
        if self.free:
            b = self.free.pop()
        elif self.evictable:                              # evict least recently used cached block
            b, _ = self.evictable.popitem(last=False)
            h = self.block_hash[b]
            if self.cached.get(h) == b:
                del self.cached[h]
            self.block_hash[b] = None
        else:
            raise OutOfBlocks()
        self.kv[b] = [None] * self.bs                     # a reused block's old KV is gone
        return b

    def _release(self, b):
        self.ref[b] -= 1
        assert self.ref[b] >= 0
        if self.ref[b] == 0:
            if self.block_hash[b] is not None:
                self.evictable[b] = None                  # published: keep contents for future hits
            else:
                self.free.append(b)                       # never published: KV may be incomplete

    # ---------------------------------------------------------------- sequences
    @staticmethod
    def _chain_hash(parent, toks):
        # SHA-256 over (parent, tokens): Python's hash() is 64-bit, so a collision could serve
        # another prefix's KV. repr() is stable for the ints, tuples and strings used here.
        return hashlib.sha256(repr((parent, tuple(toks))).encode()).hexdigest()

    def add_sequence(self, sid, prompt, namespace=None):
        """Reserve blocks for a prompt. Returns the number of leading prompt tokens whose KV is
        already in published cache blocks (prefill can skip them).

        `namespace` (for example a tenant id) salts the root of the hash chain, so sequences in
        different namespaces never share cache blocks: one tenant cannot learn from a faster
        first token that another tenant sent the same prefix. None means one shared cache."""
        assert sid not in self.tables
        table, hashes, reused = [], [], 0
        parent = None if namespace is None else ("namespace", namespace)
        n_full = len(prompt) // self.bs
        try:
            for i in range(n_full):
                toks = prompt[i * self.bs:(i + 1) * self.bs]
                h = self._chain_hash(parent, toks)
                parent = h
                hashes.append(h)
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
        self.hashes[sid] = hashes
        self.roots[sid] = None if namespace is None else ("namespace", namespace)
        self.done[sid] = reused
        return reused

    def append_token(self, sid, tok):
        """Reserve a position for a generated token. May raise OutOfBlocks (caller preempts)."""
        toks, table = self.tokens[sid], self.tables[sid]
        if len(toks) % self.bs == 0:
            b = self._take_block()
            self.ref[b] = 1
            table.append(b)
        toks.append(tok)
        if len(toks) % self.bs == 0:
            hs = self.hashes[sid]
            parent = hs[-1] if hs else self.roots[sid]
            hs.append(self._chain_hash(parent, toks[-self.bs:]))

    def computed(self, sid, n):
        """Positions [0, n) of `sid` now hold KV. Write it and publish newly full blocks."""
        toks, table = self.tokens[sid], self.tables[sid]
        n = min(n, len(toks))
        for p in range(self.done[sid], n):
            self.kv[table[p // self.bs]][p % self.bs] = toks[p]
        self.done[sid] = max(self.done[sid], n)
        if not self.prefix:
            return
        for i in range(n // self.bs):
            b, h = table[i], self.hashes[sid][i]
            if self.block_hash[b] is None and h not in self.cached:
                self.block_hash[b] = h
                self.cached[h] = b

    def read_kv(self, sid, n):
        """What attention would read for positions [0, n): raises if any KV is missing."""
        table = self.tables[sid]
        out = [self.kv[table[p // self.bs]][p % self.bs] for p in range(n)]
        if None in out:
            raise KVError("sequence %r reads uncomputed KV at position %d" % (sid, out.index(None)))
        return out

    def free_sequence(self, sid):
        for b in reversed(self.tables.pop(sid)):          # release tail first: keeps prefix blocks warm
            self._release(b)
        for d in (self.tokens, self.hashes, self.roots, self.done):
            del d[sid]

    def table(self, sid):
        return list(self.tables[sid])

    def check_invariants(self):
        """Every cached hash points at a published block whose KV is complete."""
        for h, b in self.cached.items():
            assert self.block_hash[b] == h, (h, b)
            assert None not in self.kv[b], "published block %d has missing KV" % b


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

    # 2. nothing is shared until its KV is computed (no publish on reservation)
    assert m.add_sequence("b", list(range(8)) + [99, 98]) == 0
    m.free_sequence("b")
    m.computed("a", 9)                                    # a's first two blocks are now full KV
    reused = m.add_sequence("b", list(range(8)) + [99, 98])
    assert reused == 8, reused
    assert m.table("b")[:2] == m.table("a")[:2]
    assert m.ref[m.table("a")[0]] == 2
    assert m.read_kv("b", 8) == list(range(8))

    # 3. a different first block means no reuse at all, even if later tokens match
    assert m.add_sequence("c", [42] + list(range(1, 8))) == 0

    # 4. freeing keeps published blocks cached (evictable) and they are hit again later
    m.free_sequence("a"); m.free_sequence("b"); m.free_sequence("c")
    assert m.num_free() == 10
    assert m.add_sequence("d", list(range(8))) == 8
    m.free_sequence("d")

    # 5. under memory pressure cached blocks are evicted LRU and correctness holds
    m2 = BlockManager(num_blocks=4, block_size=bs)
    m2.add_sequence("x", list(range(8))); m2.computed("x", 8)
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
    m4.add_sequence("s", list(range(12))); m4.computed("s", 12)
    m4.free_sequence("s")                                 # all three evictable (tail released first)
    m4.add_sequence("t", [7] * 8)                         # takes the free block, then evicts LRU (h2)
    m4.free_sequence("t")
    assert m4.add_sequence("u", list(range(12))) == 8     # h0, h1 hit; h2 recomputed
    m4.free_sequence("u")
    m4.check_invariants()

    # 8. cancelled mid-prefill: computed blocks are published, uncomputed ones are not
    m5 = BlockManager(num_blocks=8, block_size=bs)
    m5.add_sequence("r", list(range(12)))
    m5.computed("r", 6)                                   # block 0 full, block 1 half done
    m5.free_sequence("r")                                 # client went away
    m5.check_invariants()
    assert m5.add_sequence("retry", list(range(12))) == 4  # only the finished block is reused
    try:
        m5.read_kv("retry", 5)
        raise AssertionError("expected KVError for uncomputed position 4")
    except KVError:
        pass

    # 9. two identical prompts in flight: the second cannot hit until the first has computed
    m6 = BlockManager(num_blocks=8, block_size=bs)
    assert m6.add_sequence("first", list(range(8))) == 0
    assert m6.add_sequence("second", list(range(8))) == 0
    m6.computed("first", 8); m6.computed("second", 8)    # both finish; one block per hash wins
    m6.check_invariants()
    assert m6.add_sequence("third", list(range(8))) == 8

    # 10. a shared prompt across many requests: memory use with and without prefix caching
    system = list(range(64))                              # 4 blocks of shared system prompt
    for prefix in (False, True):
        mm = BlockManager(num_blocks=1000, block_size=16, enable_prefix_cache=prefix)
        mm.add_sequence("warm", system); mm.computed("warm", 64); mm.free_sequence("warm")
        for r in range(20):
            mm.add_sequence(r, system + [1000 + r] * 20)
        used = 1000 - mm.num_free()
        print("20 requests sharing a 64-token prefix, prefix cache %-5s: %3d blocks in use"
              % (prefix, used))
    print("all self-tests passed")


if __name__ == "__main__":
    _test()
