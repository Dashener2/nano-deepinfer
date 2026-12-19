import unittest
from minideepinfer.verify_qwen15_moe_ep import status_from_result


class Qwen15EpStatusTests(unittest.TestCase):
    def test_three_state_statuses(self):
        self.assertEqual(status_from_result({'passed': True, 'skipped': False}), 'PASS')
        self.assertEqual(status_from_result({'passed': False, 'skipped': False}), 'FAIL')
        self.assertEqual(status_from_result({'passed': False, 'skipped': True}), 'SKIPPED')
        self.assertEqual(status_from_result({'passed': True, 'skipped': True}), 'SKIPPED')
