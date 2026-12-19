import asyncio
import inspect
import time
from typing import Callable, Any, Coroutine

async def py_async(fn: Callable[..., Any], *args: Any) -> Any:
    """
    Bridges a synchronous function to an asynchronous context using a threadpool.

    Args:
        fn: The synchronous function to execute.
        *args: Positional arguments to pass to the function.

    Returns:
        The result of the function call.
    """
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, fn, *args)
    if inspect.isawaitable(result):
        # fn was itself a coroutine function: the executor returned an
        # un-awaited coroutine; await it on this loop.
        return await result
    return result

if __name__ == "__main__":
    import unittest

    def sync_add(a: int, b: int) -> int:
        time.sleep(0.1)
        return a + b

    def sync_get_name() -> str:
        return "test_user"

    class TestPyAsyncBridge(unittest.TestCase):
        def test_py_async_addition(self):
            async def run_test():
                result = await py_async(sync_add, 5, 10)
                self.assertEqual(result, 15)
            
            asyncio.run(run_test())

        def test_py_async_string(self):
            async def run_test():
                result = await py_async(sync_get_name)
                self.assertEqual(result, "test_user")
            
            asyncio.run(run_test())

    suite = unittest.TestLoader().loadTestsFromTestCase(TestPyAsyncBridge)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    
    if result.wasSuccessful():
        print("PY_ASYNC_BRIDGE_OK")
