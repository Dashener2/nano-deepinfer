import unittest
import queue

from minideepinfer.pd_process import RoutedDecodeProxy


class FakeProxy:
    def __init__(self):
        self.calls = []
        self.alive = False

    def start(self):
        self.alive = True

    def stop(self):
        self.calls.append(('stop',))
        self.alive = False

    def join(self, timeout):
        self.calls.append(('join', timeout))

    def is_alive(self):
        return self.alive

    def reserve(self, *args, **kwargs):
        self.calls.append(('reserve', args, kwargs))

    def import_state(self, *args):
        self.calls.append(('import', args))

    def release(self, *args):
        self.calls.append(('release', args))

    def cancel(self, *args):
        self.calls.append(('cancel', args))


class RoutedDecodeProxyTests(unittest.TestCase):
    def test_routes_and_releases_through_selected_process(self):
        p0, p1 = FakeProxy(), FakeProxy()
        proxy = RoutedDecodeProxy({'d0': p0, 'd1': p1}, {'d0': 8, 'd1': 8})
        proxy.start()
        proxy.reserve('A', 2, 3, None)
        worker = next(name for name, target in proxy.router.workers.items()
                      if 'A' in target.reservations)
        selected = p0 if worker == 'd0' else p1
        other = p1 if worker == 'd0' else p0
        proxy.import_state('A', {'state': True})
        proxy.release('A')
        self.assertTrue(any(call[0] == 'reserve' for call in selected.calls))
        self.assertTrue(any(call[0] == 'import' for call in selected.calls))
        self.assertTrue(any(call[0] == 'release' for call in selected.calls))
        self.assertFalse(any(call[0] == 'reserve' for call in other.calls))

    def test_failed_process_isolated_and_request_fails_over(self):
        proxy = RoutedDecodeProxy({'d0': FakeProxy(), 'd1': FakeProxy()}, {'d0': 8, 'd1': 8})
        proxy.reserve('A', 2, 3, None)
        old = proxy.assignments['A']
        self.assertEqual(proxy.mark_failed(old, 'exit'), ['A'])
        new = proxy.failover('A')
        self.assertNotEqual(old, new)
        self.assertEqual(proxy.assignments['A'], new)

    def test_no_capacity_becomes_reserved_rejection_and_events_are_tagged(self):
        events = queue.Queue()
        child_events = queue.Queue()
        proxy = RoutedDecodeProxy({'d0': FakeProxy()}, {'d0': 2},
                                   event_sink=events, event_queues={'d0': child_events})
        proxy.reserve('A', 2, 2, None)
        rejection = events.get_nowait()
        self.assertFalse(rejection['ok'])
        proxy.start()
        child_events.put(dict(event='failed', request_id='A', error='boom'))
        self.assertEqual(events.get(timeout=1)['worker'], 'd0')
        proxy.stop()
        proxy.join()
