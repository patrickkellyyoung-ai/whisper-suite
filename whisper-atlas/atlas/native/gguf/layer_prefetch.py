"""Async Background Layer Prefetcher During Model Warm-Start (ATLAS3-033-R2)."""
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, Optional


class LayerPrefetcher:
    def __init__(self, loader_fn: Callable[[int], Any], max_workers: int = 2):
        self.loader_fn = loader_fn
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="gguf-prefetch")
        self._futures: Dict[int, Future] = {}

    def prefetch(self, layer_indices: Iterable[int]) -> None:
        for idx in layer_indices:
            if idx not in self._futures:
                self._futures[idx] = self._executor.submit(self.loader_fn, idx)

    def is_ready(self, layer_idx: int) -> bool:
        fut = self._futures.get(layer_idx)
        return fut is not None and fut.done()

    def get_layer(self, layer_idx: int, timeout: Optional[float] = 5.0) -> Any:
        if layer_idx not in self._futures:
            self._futures[layer_idx] = self._executor.submit(self.loader_fn, layer_idx)
        return self._futures[layer_idx].result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
