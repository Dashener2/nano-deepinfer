import unittest
from benchmarks.bench_002f import pure_workload

class Bench002FTests(unittest.TestCase):
    def test_pure_decode_workload_is_fixed(self):
        work=pure_workload()
        self.assertEqual(len(work),3)
        self.assertEqual([len(x['prompt_ids']) for x in work],[8,8,8])
        self.assertEqual([x['max_new_tokens'] for x in work],[65,65,65])
        self.assertEqual([x['arrival_round'] for x in work],[0,0,0])
