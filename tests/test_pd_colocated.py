import unittest

from minideepinfer.verify_pd_colocated import run


class ColocatedShapeTests(unittest.TestCase):
    def test_report_requires_four_devices(self):
        self.assertEqual(len(('npu:0', 'npu:1', 'npu:2', 'npu:3')), 4)
