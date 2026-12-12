import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from atlas.batch.router import ModelRequestRouter
from atlas.cancellation import CancelledError
from atlas.engine.scheduler import RequestScheduler, SchedulerClosedError


class BatchRouterTests(unittest.TestCase):
    def test_concurrent_model_results_and_factory_once(self):
        created = []

        def factory(model):
            created.append(model)
            return RequestScheduler()

        with ModelRequestRouter(factory) as router:
            def submit(i):
                model = "A" if i % 2 else "B"
                handle = router.submit(model, lambda token: (model, i * i, token.session_id))
                return model, i, handle

            with ThreadPoolExecutor(max_workers=8) as pool:
                handles = list(pool.map(submit, range(32)))
            sessions = []
            for model, i, handle in handles:
                result_model, value, session = handle.result(5)
                self.assertEqual(result_model, model)
                self.assertEqual(value, i * i)
                self.assertEqual(handle.label, model)
                sessions.append(session)
            self.assertEqual(len(set(sessions)), 32)
            self.assertCountEqual(created, ["A", "B"])
            self.assertEqual(router.stats()["A"]["done"], 16)
            self.assertEqual(router.stats()["B"]["done"], 16)

    def test_blocked_model_does_not_block_other_and_cancel_is_local(self):
        started = threading.Event()
        release = threading.Event()

        def blocked(token):
            started.set()
            if not release.wait(5):
                raise TimeoutError("test gate did not release")
            return "A"

        with ModelRequestRouter() as router:
            try:
                running = router.submit("A", blocked)
                self.assertTrue(started.wait(5))
                queued = router.submit("A", lambda token: "should not execute")
                self.assertTrue(queued.cancel("audit cancellation"))
                other = router.submit("B", lambda token: sum(range(101)))
                self.assertEqual(other.result(2), 5050)
                self.assertFalse(running.done())
            finally:
                release.set()
            self.assertEqual(running.result(5), "A")
            with self.assertRaises(CancelledError):
                queued.result(5)

    def test_factory_error_and_request_error_are_not_hidden(self):
        def factory(model):
            if model == "missing":
                raise FileNotFoundError(model)
            return RequestScheduler()

        def failing(token):
            raise ArithmeticError("inference failed")

        with ModelRequestRouter(factory) as router:
            with self.assertRaises(FileNotFoundError):
                router.submit("missing", failing)
            self.assertNotIn("missing", router.stats())
            failed = router.submit("A", failing)
            with self.assertRaisesRegex(ArithmeticError, "inference failed"):
                failed.result(5)
            self.assertEqual(router.submit("B", lambda token: 7 * 9).result(5), 63)

    def test_registration_and_shutdown(self):
        router = ModelRequestRouter()
        scheduler = RequestScheduler()
        try:
            router.register("A", scheduler)
            with self.assertRaises(ValueError):
                router.register("B", scheduler)
            with self.assertRaises(ValueError):
                router.submit("", lambda token: 1)
            router.shutdown()
            with self.assertRaises(SchedulerClosedError):
                router.submit("A", lambda token: 1)
        finally:
            router.shutdown()


if __name__ == "__main__":
    unittest.main()
