"""Fixed-size KV block table. Pages are never split, so free blocks do not fragment."""

from __future__ import annotations

TOKENS_PER_BLOCK = 16


class PagedAllocError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class Block:
    def __init__(self, block_id: int, pool: str):
        self.block_id = block_id
        self.pool = pool
        self.refcount = 0


class PagedAllocator:
    def __init__(self, gpu_blocks: int, cpu_blocks: int, tokens_per_block: int = TOKENS_PER_BLOCK):
        if gpu_blocks < 0 or cpu_blocks < 0 or tokens_per_block < 1:
            raise PagedAllocError("malformed", "pool sizes must be non-negative")
        self.tokens_per_block = tokens_per_block
        self._blocks: dict[int, Block] = {}
        self._free: dict[str, list[int]] = {"gpu": [], "cpu": []}
        next_id = 0
        for pool, count in (("gpu", gpu_blocks), ("cpu", cpu_blocks)):
            for _ in range(count):
                self._blocks[next_id] = Block(next_id, pool)
                self._free[pool].append(next_id)
                next_id += 1
        self._seqs: dict[str, list[int]] = {}

    def blocks_for_tokens(self, n_tokens: int) -> int:
        if n_tokens < 1:
            raise PagedAllocError("malformed", "n_tokens must be positive")
        return (n_tokens + self.tokens_per_block - 1) // self.tokens_per_block

    def alloc(self, seq_id: str, n_tokens: int, prefer: str = "gpu") -> list[int]:
        if prefer not in ("gpu", "cpu"):
            raise PagedAllocError("malformed", f"unknown pool {prefer}")
        if seq_id in self._seqs:
            raise PagedAllocError("duplicate", seq_id)
        need = self.blocks_for_tokens(n_tokens)
        order = ["gpu", "cpu"] if prefer == "gpu" else ["cpu", "gpu"]
        chosen: list[int] = []
        taken: dict[str, list[int]] = {"gpu": [], "cpu": []}
        for pool in order:
            while len(chosen) < need and self._free[pool]:
                block_id = self._free[pool].pop()
                taken[pool].append(block_id)
                chosen.append(block_id)
        if len(chosen) < need:
            for pool, ids in taken.items():
                self._free[pool].extend(ids)
            raise PagedAllocError("oom", f"needed {need} blocks, held {len(chosen)}")
        for block_id in chosen:
            self._blocks[block_id].refcount += 1
        self._seqs[seq_id] = list(chosen)
        return list(chosen)

    def share(self, src_seq: str, dst_seq: str, n_blocks: int) -> list[int]:
        """Reference the prefix of src. Refcount rises. No new physical page is taken."""
        if src_seq not in self._seqs:
            raise PagedAllocError("missing", src_seq)
        if dst_seq in self._seqs:
            raise PagedAllocError("duplicate", dst_seq)
        src = self._seqs[src_seq]
        if n_blocks < 1 or n_blocks > len(src):
            raise PagedAllocError("malformed", "share length")
        shared = src[:n_blocks]
        for block_id in shared:
            self._blocks[block_id].refcount += 1
        self._seqs[dst_seq] = list(shared)
        return list(shared)

    def free(self, seq_id: str) -> None:
        if seq_id not in self._seqs:
            raise PagedAllocError("missing", seq_id)
        for block_id in self._seqs.pop(seq_id):
            block = self._blocks[block_id]
            block.refcount -= 1
            if block.refcount == 0:
                self._free[block.pool].append(block_id)
            elif block.refcount < 0:
                raise PagedAllocError("corrupt", f"refcount {block.refcount}")

    def leaked(self) -> int:
        return sum(1 for block in self._blocks.values() if block.refcount > 0)

    def free_count(self) -> int:
        return sum(len(ids) for ids in self._free.values())


def main() -> None:
    alloc = PagedAllocator(gpu_blocks=4, cpu_blocks=2)
    a = alloc.alloc("a", 32, prefer="gpu")  # 2 blocks
    if len(a) != 2 or len(set(a)) != 2:
        raise SystemExit(f"alloc {a}")
    b = alloc.share("a", "b", 2)
    if b != a:
        raise SystemExit("share did not reuse the prefix")
    if any(alloc._blocks[i].refcount != 2 for i in a):
        raise SystemExit("refcount")
    alloc.free("a")
    if alloc.leaked() != 2:
        raise SystemExit("share dropped early")
    # Full table: 4 left. 17 tokens need 2 blocks. Two of those fit, the third spills or ooms.
    alloc.alloc("c", 17)
    alloc.alloc("d", 17)
    try:
        alloc.alloc("e", 17)
        raise SystemExit("oom was not raised")
    except PagedAllocError as exc:
        if exc.code != "oom":
            raise
    alloc.free("b")
    alloc.free("c")
    alloc.free("d")
    if alloc.leaked() != 0 or alloc.free_count() != 6:
        raise SystemExit(f"leak leaked={alloc.leaked()} free={alloc.free_count()}")
    # Reuse is exact: a freed page comes back whole.
    again = alloc.alloc("again", 16)
    if len(again) != 1:
        raise SystemExit("fragmented alloc")
    alloc.free("again")
    if alloc.leaked() != 0:
        raise SystemExit("final leak")
    print(f"blocks=6 leaked=0 tokens_per_block={alloc.tokens_per_block}")
    print("ATLAS-406_OK")
    print("PASS")


if __name__ == "__main__":
    main()
