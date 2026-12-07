"""Round-robin prefill policy: admission, rotation, decode priority and cleanup."""

import unittest

from minideepinfer import BatchEngine, Status


class ConstantRunner:
    def __init__(self):
        self.batches = []
        self.released = []

    def run_batch(self, steps):
        self.batches.append(tuple(steps))
        return tuple(7 if step.is_last_prompt_chunk else None for step in steps)

    def release(self, request_id):
        self.released.append(request_id)


class FairScheduleTests(unittest.TestCase):
    def test_fair_admits_a_waiting_request_before_the_running_long_prefill(self):
        fifo = BatchEngine(ConstantRunner(), 64, 2, 4, True)
        fair = BatchEngine(ConstantRunner(), 64, 2, 4, True, prefill_policy="round_robin")
        for engine in (fifo, fair):
            engine.submit(tuple(range(1, 9)), 2)
            engine.step()
            engine.submit(tuple(range(20, 26)), 2)
            engine.step()
        self.assertEqual([s.phase for s in fifo.runner.batches[1]], ["prefill"])
        self.assertEqual([s.phase for s in fair.runner.batches[1]], ["prefill", "prefill"])
        self.assertEqual([len(s.input_ids) for s in fair.runner.batches[1]], [2, 2])
        for engine in (fifo, fair):
            list(engine.run())
            self.assertEqual(engine.cache.free_count, 64)
        self.assertEqual(set(fifo.runner.released), set(fair.runner.released))

    def test_prefill_share_rotates_and_stays_contiguous(self):
        engine = BatchEngine(ConstantRunner(), 64, 2, 6, True, prefill_policy="round_robin")
        a = engine.submit(tuple(range(1, 13)), 1)
        b = engine.submit(tuple(range(20, 32)), 1)
        first = engine.step()
        second = engine.step()
        self.assertEqual([(s.request_id, len(s.input_ids)) for s in engine.runner.batches[0]],
                         [(a.request_id, 3), (b.request_id, 3)])
        self.assertEqual([(s.request_id, len(s.input_ids)) for s in engine.runner.batches[1]],
                         [(b.request_id, 3), (a.request_id, 3)])
        self.assertEqual([s.positions for s in engine.runner.batches[1]],
                         [(3, 4, 5), (3, 4, 5)])
        list(engine.run())
        self.assertEqual((a.output_ids, b.output_ids), ([7], [7]))
        self.assertEqual(engine.cache.free_count, 64)

    def test_decode_still_gets_one_token_before_round_robin_prefills(self):
        engine = BatchEngine(ConstantRunner(), 64, 3, 8, True, prefill_policy="round_robin")
        a = engine.submit(tuple(range(1, 5)), 3)
        engine.step()
        b = engine.submit(tuple(range(20, 32)), 2)
        c = engine.submit(tuple(range(40, 48)), 2)
        engine.step()
        plans = engine.runner.batches[-1]
        self.assertEqual(plans[0].request_id, a.request_id)
        self.assertEqual(plans[0].phase, "decode")
        self.assertTrue(all(step.phase == "prefill" for step in plans[1:]))
        self.assertLessEqual(sum(len(step.input_ids) for step in plans), 8)
        list(engine.run())
        self.assertEqual(engine.cache.free_count, 64)

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            BatchEngine(ConstantRunner(), 8, 1, 4, True, prefill_policy="shortest")


if __name__ == "__main__":
    unittest.main()
