import unittest

from minideepinfer.verify_pd_topology import verify_topology


class TopologyMatrixTests(unittest.TestCase):
    def test_all_topologies_pass_control_plane_with_two_devices_blocked_physical(self):
        for name in ('1p2d', '2p1d', '2p2d', '1p3d', '3p1d', '4colocated'):
            with self.subTest(topology=name):
                report = verify_topology(name, available_devices=2)
                self.assertTrue(report['control_plane_passed'])
                self.assertEqual(report['end_to_end'], 'not_run')

    def test_four_devices_unblocks_topology_preflight(self):
        for name in ('1p2d', '2p1d', '2p2d', '1p3d', '3p1d', '4colocated'):
            with self.subTest(topology=name):
                report = verify_topology(name, available_devices=4)
                self.assertEqual(report['device_preflight'], 'passed')
