import unittest

from minideepinfer.pd_router import DecodeRouteError
from minideepinfer.pd_topology import TopologyController


class TopologyControllerTests(unittest.TestCase):
    def test_2p1d_balances_prefill_and_single_decode(self):
        controller = TopologyController('2p1d', capacity=4)
        first = controller.submit('A', 2)
        second = controller.submit('B', 2)
        self.assertNotEqual(first['prefill'], second['prefill'])
        self.assertEqual(first['decode'], second['decode'])

    def test_2p2d_routes_capacity_and_failover(self):
        controller = TopologyController('2p2d', capacity=6)
        first = controller.submit('A', 4)
        second = controller.submit('B', 2)
        self.assertNotEqual(first['decode'], second['decode'])
        self.assertEqual(controller.fail_worker(first['decode']), ['A'])
        self.assertEqual(controller.failover('A'), second['decode'])

    def test_1p3d_filters_full_targets(self):
        controller = TopologyController('1p3d', capacity=4)
        controller.submit('A', 4)
        controller.submit('B', 4)
        controller.submit('C', 4)
        with self.assertRaises(DecodeRouteError):
            controller.submit('D', 1)

    def test_4colocated_has_four_prefill_targets(self):
        controller = TopologyController('4colocated', capacity=4)
        rows = [controller.submit(name, 1) for name in 'ABCD']
        self.assertEqual({row['prefill'] for row in rows},
                         {'prefill-0', 'prefill-1', 'prefill-2', 'prefill-3'})
        self.assertEqual({row['decode'] for row in rows},
                         {'prefill-0', 'prefill-1', 'prefill-2', 'prefill-3'})
