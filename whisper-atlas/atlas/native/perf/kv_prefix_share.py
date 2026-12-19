"""Zero-copy KV prefix sharing across concurrent requests (Whisper ATLAS v3.0).

ATLAS3-123-R2. A prefix cache over token sequences. Requests that share a
prompt prefix reference the same cached KV block handles instead of copying
them. Blocks are reference counted; a block is only evictable when no request
pins it. Eviction is LRU over unpinned blocks.

This module is the bookkeeping layer. It does not allocate tensors: a KV
"block" is an opaque handle supplied by the allocator passed in, so the same
logic runs against real device memory or a host stand-in.
"""

import sys
from collections import OrderedDict

PASS_TOKEN = "PASS ATLAS3-123-R2 kv_prefix_share"
BLOCK_TOKENS = 4


class PrefixShareError(Exception):
    pass


class _Node:
    __slots__ = ("key", "block", "children", "refs", "parent")

    def __init__(self, key, block, parent):
        self.key = key          # tuple of BLOCK_TOKENS token ids
        self.block = block      # opaque KV handle returned by the allocator
        self.children = {}
        self.refs = 0           # number of active requests pinning this block
        self.parent = parent


class KVPrefixShare:
    """Shares KV blocks between requests with a common token prefix.

    allocator: object with alloc() -> handle and free(handle). Handles are
    opaque. The allocator is called once per new block; shared blocks are
    never copied.
    """

    def __init__(self, allocator, capacity_blocks=64):
        if capacity_blocks < 1:
            raise ValueError("capacity_blocks must be >= 1")
        self._alloc = allocator
        self._capacity = capacity_blocks
        self._root = _Node(None, None, None)
        self._lru = OrderedDict()      # node id -> node, unpinned blocks only
        self._nodes = 0
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "allocs": 0}

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _chunks(tokens):
        full = len(tokens) // BLOCK_TOKENS
        return [tuple(tokens[i * BLOCK_TOKENS:(i + 1) * BLOCK_TOKENS]) for i in range(full)]

    def _touch(self, node):
        key = id(node)
        if node.refs == 0:
            self._lru.pop(key, None)
            self._lru[key] = node

    def _evict_one(self):
        for key, node in self._lru.items():
            if node.refs != 0:
                continue
            if node.children:
                continue
            del self._lru[key]
            del node.parent.children[node.key]
            self._alloc.free(node.block)
            self._nodes -= 1
            self.stats["evictions"] += 1
            return True
        return False

    def _ensure_room(self):
        while self._nodes >= self._capacity:
            if not self._evict_one():
                raise PrefixShareError("cache full: every block is pinned")

    # -- public API --------------------------------------------------------

    def acquire(self, tokens):
        """Pin the KV blocks for tokens, creating missing ones.

        Returns (blocks, shared_tokens): the handle list for all full blocks,
        and how many leading tokens were served from already-cached blocks.
        Caller must call release() with the same tokens when done.
        """
        chunks = self._chunks(tokens)
        node = self._root
        blocks = []
        shared = 0
        matching = True
        path = []
        for chunk in chunks:
            child = node.children.get(chunk)
            if child is None:
                matching = False
                self._ensure_room()
                child = _Node(chunk, self._alloc.alloc(), node)
                self.stats["allocs"] += 1
                self.stats["misses"] += 1
                node.children[chunk] = child
                self._nodes += 1
            else:
                if matching:
                    shared += BLOCK_TOKENS
                self.stats["hits"] += 1 if matching else 0
            child.refs += 1
            self._lru.pop(id(child), None)
            blocks.append(child.block)
            path.append(child)
            node = child
        return blocks, shared, path

    def release(self, path):
        """Unpin a path returned by acquire(). Blocks become evictable at refs 0."""
        for node in reversed(path):
            if node.refs <= 0:
                raise PrefixShareError("release of unpinned block")
            node.refs -= 1
            if node.refs == 0:
                self._touch(node)

    def size(self):
        return self._nodes


class _CountingAllocator:
    def __init__(self):
        self.live = set()
        self._next = 0

    def alloc(self):
        self._next += 1
        self.live.add(self._next)
        return self._next

    def free(self, handle):
        if handle not in self.live:
            raise AssertionError("double free of %r" % handle)
        self.live.remove(handle)


def _selftest():
    alloc = _CountingAllocator()
    cache = KVPrefixShare(alloc, capacity_blocks=6)

    sys_prompt = list(range(100, 108))          # 2 full blocks
    a_tokens = sys_prompt + [1, 2, 3, 4]        # + 1 block
    b_tokens = sys_prompt + [9, 9, 9, 9]        # shares the 2-block prefix

    blocks_a, shared_a, path_a = cache.acquire(a_tokens)
    assert len(blocks_a) == 3 and shared_a == 0
    assert cache.stats["allocs"] == 3

    blocks_b, shared_b, path_b = cache.acquire(b_tokens)
    # zero-copy: the first two handles are the very same objects
    assert blocks_b[:2] == blocks_a[:2], (blocks_a, blocks_b)
    assert blocks_b[2] != blocks_a[2]
    assert shared_b == 8
    assert cache.stats["allocs"] == 4           # only one new block for B

    # pinned blocks cannot be evicted even under pressure
    blocks_c, _, path_c = cache.acquire(list(range(200, 208)))  # 2 blocks, fills cap of 6
    assert cache.size() <= 6
    try:
        cache.acquire(list(range(300, 332)))    # needs 8 new blocks, all pinned
        raise AssertionError("expected PrefixShareError")
    except PrefixShareError:
        pass

    # releasing makes blocks evictable; LRU frees the oldest unpinned leaf
    cache.release(path_a)
    cache.release(path_b)
    cache.release(path_c)
    before = cache.stats["evictions"]
    cache.acquire(list(range(400, 408)))        # forces evictions
    assert cache.stats["evictions"] > before
    assert cache.size() <= 6

    # no double free ever occurred (allocator asserts on it)
    # a released path cannot be released twice
    try:
        cache.release(path_a)
        raise AssertionError("double release accepted")
    except PrefixShareError:
        pass

    # partial trailing tokens are not cached
    blocks_d, shared_d, path_d = cache.acquire([7, 7, 7])
    assert blocks_d == [] and shared_d == 0
    cache.release(path_d)
    return True


def main(argv=None):
    _selftest()
    print("SELFTEST OK")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
