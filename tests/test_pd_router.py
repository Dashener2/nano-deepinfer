import unittest

from minideepinfer.pd_router import DecodeRouteError, PDDecodeRouter


class PDDecodeRouterTests(unittest.TestCase):
    def test_routes_to_least_used_healthy_worker(self):
        router = PDDecodeRouter({'decode-0': 4, 'decode-1': 4})
        self.assertEqual(router.choose('A', 2), 'decode-0')
        self.assertEqual(router.choose('B', 2), 'decode-1')

    def test_filters_workers_without_capacity(self):
        router = PDDecodeRouter({'decode-0': 2, 'decode-1': 4})
        router.update_capacity('decode-0', 1)
        self.assertEqual(router.choose('A', 2), 'decode-1')
        with self.assertRaises(DecodeRouteError):
            router.choose('B', 3)

    def test_failed_worker_isolated_and_requests_fail_over(self):
        router = PDDecodeRouter({'decode-0': 4, 'decode-1': 4})
        router.choose('A', 2)
        self.assertEqual(router.mark_failed('decode-0', 'process exited'), ['A'])
        self.assertEqual(router.mark_failed('decode-0', 'duplicate'), [])
        self.assertEqual(router.failover('A', 2, failed_worker='decode-0'), 'decode-1')
        self.assertEqual(router.status()['decode-0']['health'], 'failed')

    def test_release_restores_capacity_and_is_idempotent(self):
        router = PDDecodeRouter({'decode-0': 3, 'decode-1': 3})
        router.choose('A', 3)
        self.assertEqual(router.release('A'), 'decode-0')
        self.assertIsNone(router.release('A'))
        self.assertEqual(router.status()['decode-0']['free_slots'], 3)

    def test_unknown_worker_and_invalid_capacity_are_rejected(self):
        with self.assertRaises(ValueError):
            PDDecodeRouter({'decode-0': 0})
        router = PDDecodeRouter({'decode-0': 2})
        with self.assertRaises(ValueError):
            router.update_capacity('decode-0', 3)
        with self.assertRaises(KeyError):
            router.mark_failed('missing', 'gone')
