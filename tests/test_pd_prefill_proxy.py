import unittest

from minideepinfer.pd_process import RoutedPrefillProxy


class FakePrefill:
    def __init__(self):
        self.calls = []
        self.alive = False

    def start(self): self.alive = True
    def stop(self): self.alive = False
    def join(self, timeout): self.calls.append(('join', timeout))
    def is_alive(self): return self.alive
    def submit(self, *args): self.calls.append(('submit', args))
    def release(self, *args): self.calls.append(('release', args))
    def cancel(self, *args): self.calls.append(('cancel', args))


class RoutedPrefillProxyTests(unittest.TestCase):
    def test_balances_prefill_requests_and_releases_owner(self):
        p0, p1 = FakePrefill(), FakePrefill()
        proxy = RoutedPrefillProxy({'p0': p0, 'p1': p1})
        proxy.submit('A', (1,), 2, None)
        proxy.submit('B', (1,), 2, None)
        self.assertNotEqual(proxy.assignments['A'], proxy.assignments['B'])
        proxy.release('A')
        self.assertEqual(sum(proxy.inflight.values()), 1)

    def test_failed_prefill_isolated(self):
        p0, p1 = FakePrefill(), FakePrefill()
        proxy = RoutedPrefillProxy({'p0': p0, 'p1': p1})
        proxy.submit('A', (1,), 2, None)
        self.assertEqual(proxy.mark_failed('p0', 'exit'), ['A'])
        proxy.submit('B', (1,), 2, None)
        self.assertEqual(proxy.assignments['B'], 'p1')
